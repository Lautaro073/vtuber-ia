import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { discoverProviderModels } from "../lib/ai/model-catalog.js";
import { ProviderDisabledError, ProviderRegistry } from "../lib/ai/provider-registry.js";

const ORDER = ["agy", "claude-code", "codex-cli", "opencode"];

function definitions(overrides = {}) {
  return ORDER.map(id => ({
    id,
    label: id,
    capabilities: id === "agy" || id === "claude-code" ? ["text", "vision"] : ["text"],
    onDemand: id === "codex-cli" || id === "opencode",
    checkAvailable: async () => true,
    discoverModels: async () => [`${id}:${id}-model`],
    createClient: async ({ role, model }) => ({ name: role, model, stop() {} }),
    ...overrides[id],
  }));
}

function registryAt(t, options = {}) {
  const root = mkdtempSync(join(tmpdir(), "nyra-provider-registry-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const settingsFile = join(root, "providers.json");
  return {
    settingsFile,
    registry: new ProviderRegistry({
      definitions: definitions(options.overrides),
      settingsFile,
      preferredOrder: ORDER,
      initialProvider: options.initialProvider || "agy",
      initialModel: options.initialModel,
    }),
  };
}

test("initialization enables only the configured provider without saved settings", async (t) => {
  const { registry } = registryAt(t, { initialProvider: "claude-code" });

  await registry.initialize();
  const state = registry.snapshot();

  assert.deepEqual(state.providers.filter(provider => provider.enabled).map(provider => provider.id), ["claude-code"]);
  assert.equal(state.currentModel, "claude-code:claude-code-model");
});

test("startup does not discover models for disabled providers", async (t) => {
  let disabledDiscoveries = 0;
  const { registry } = registryAt(t, {
    initialProvider: "agy",
    overrides: {
      opencode: {
        discoverModels: async () => {
          disabledDiscoveries++;
          return ["opencode:opencode-model"];
        },
      },
    },
  });

  await registry.initialize();

  assert.equal(disabledDiscoveries, 0);
  assert.deepEqual(registry.snapshot().providers.find(provider => provider.id === "opencode").models, []);
});

test("a corrupt settings file falls back to the configured provider", async (t) => {
  const { registry, settingsFile } = registryAt(t, { initialProvider: "codex-cli" });
  writeFileSync(settingsFile, "{not json");

  await registry.initialize();

  assert.deepEqual(registry.snapshot().providers.filter(provider => provider.enabled).map(provider => provider.id), ["codex-cli"]);
  assert.doesNotThrow(() => JSON.parse(readFileSync(settingsFile, "utf8")));
});

test("saved provider booleans survive a second registry instance", async (t) => {
  const { registry, settingsFile } = registryAt(t);
  await registry.initialize();
  await registry.setEnabled("opencode", true);
  await registry.setEnabled("agy", false);

  const restored = new ProviderRegistry({
    definitions: definitions(),
    settingsFile,
    preferredOrder: ORDER,
    initialProvider: "agy",
  });
  await restored.initialize();

  assert.deepEqual(restored.snapshot().providers.filter(provider => provider.enabled).map(provider => provider.id), ["opencode"]);
});

test("the chosen vision model survives a second registry instance", async (t) => {
  const { registry, settingsFile } = registryAt(t);
  await registry.initialize();
  await registry.rememberVisionModel("agy:agy-model");

  const restored = new ProviderRegistry({ definitions: definitions(), settingsFile, preferredOrder: ORDER, initialProvider: "agy" });
  await restored.initialize();

  assert.equal(restored.visionModel, "agy:agy-model");
  assert.deepEqual(restored.snapshot().models, ["agy:agy-model"]); // sin repetirlo
});

// claude-code elegido con su segundo modelo; installed decide si el CLI aparece en cada arranque
function missingClaude(t) {
  const cli = { installed: false };
  const overrides = {
    "claude-code": {
      checkAvailable: async () => cli.installed,
      discoverModels: async () => ["claude-code:first", "claude-code:chosen"],
    },
  };
  const { registry, settingsFile } = registryAt(t, { overrides });
  const choice = {
    enabled: { agy: false, "claude-code": true, "codex-cli": false, opencode: false },
    currentModel: "claude-code:chosen",
    visionModel: null,
  };
  writeFileSync(settingsFile, JSON.stringify(choice));
  return {
    cli,
    choice,
    registry,
    saved: () => JSON.parse(readFileSync(settingsFile, "utf8")),
    restart: () => new ProviderRegistry({ definitions: definitions(overrides), settingsFile, preferredOrder: ORDER, initialProvider: "agy" }),
  };
}

test("a chosen provider missing at one startup keeps its saved choice and comes back at the next", async (t) => {
  const { cli, choice, registry, saved, restart } = missingClaude(t);

  await registry.initialize();
  const claude = registry.snapshot().providers.find(provider => provider.id === "claude-code");
  assert.deepEqual([claude.enabled, claude.status], [false, "no encontrado"]);
  assert.equal(registry.snapshot().currentModel, null);
  assert.deepEqual(saved(), choice);

  // nada de lo que se guarda en esa sesión pisa la elección
  await assert.rejects(() => registry.setEnabled("claude-code", true), /no encontrado/);
  await registry.setEnabled("agy", true);
  await registry.rememberVisionModel("agy:agy-model");
  await registry.setCurrentModel("agy:agy-model", { automatic: true });
  assert.equal(registry.snapshot().currentModel, "agy:agy-model");
  assert.deepEqual(saved(), { ...choice, enabled: { ...choice.enabled, agy: true }, visionModel: "agy:agy-model" });

  cli.installed = true;
  const next = restart();
  await next.initialize();
  assert.equal(next.snapshot().currentModel, "claude-code:chosen");
});

test("what the person changes while a provider is missing replaces the saved choice", async (t) => {
  const changes = [
    [registry => registry.setCurrentModel("agy:agy-model"), true, "agy:agy-model"],
    [registry => registry.setEnabled("claude-code", false), false, "agy:agy-model"],
    [(registry, cli) => { cli.installed = true; return registry.setEnabled("claude-code", true); }, true, "claude-code:chosen"],
  ];
  for (const [change, claudeEnabled, currentModel] of changes) {
    const { cli, registry, saved } = missingClaude(t);
    await registry.initialize();
    await registry.setEnabled("agy", true);

    await change(registry, cli);

    assert.equal(registry.snapshot().currentModel, currentModel);
    assert.equal(saved().currentModel, currentModel);
    assert.equal(saved().enabled["claude-code"], claudeEnabled);
  }
});

test("a first run that finds no CLI saves nothing, so the next one chooses again", async (t) => {
  let installed = false;
  const overrides = Object.fromEntries(ORDER.map(id => [id, { checkAvailable: async () => installed }]));
  const { registry, settingsFile } = registryAt(t, { overrides });
  await registry.initialize();
  await assert.rejects(() => registry.setEnabled("agy", true), /no encontrado/);

  installed = true;
  const next = new ProviderRegistry({ definitions: definitions(overrides), settingsFile, preferredOrder: ORDER, initialProvider: "agy" });
  await next.initialize();
  assert.equal(next.snapshot().currentModel, "agy:agy-model");
});

test("an automatic model switch is used in the session but the saved choice stays", async (t) => {
  const { cli, registry, saved } = missingClaude(t);
  cli.installed = true;
  await registry.initialize();
  await registry.setEnabled("agy", true);

  for (const replacement of ["agy:agy-model", "claude-code:first", "agy:agy-model"]) { // el reemplazo también puede fallar
    await registry.setCurrentModel(replacement, { automatic: true });
    assert.equal(registry.snapshot().currentModel, replacement);
    assert.equal(saved().currentModel, "claude-code:chosen");
  }

  await registry.setEnabled("agy", false); // sin el reemplazo vuelve al elegido, no al primero de la lista
  assert.equal(registry.snapshot().currentModel, "claude-code:chosen");

  await registry.setCurrentModel("claude-code:first"); // ahora sí lo cambia la persona
  assert.equal(saved().currentModel, "claude-code:first");
});

test("a failed or empty model list keeps the chosen models", async (t) => {
  let installed = true;
  let listed; // lo que imprime "agy models"; null = el comando falla
  const overrides = {
    agy: {
      checkAvailable: async () => installed,
      discoverModels: () => discoverProviderModels({ id: "agy", path: "agy", defaultModel: "default" }, {
        execFileImpl: (_command, _args, _options, done) => done(listed === null ? new Error("timeout") : null, listed),
      }),
    },
  };
  const { settingsFile } = registryAt(t);
  const choice = {
    enabled: { agy: true, "claude-code": false, "codex-cli": false, opencode: false },
    currentModel: "agy:chosen",
    visionModel: "agy:seer",
  };
  writeFileSync(settingsFile, JSON.stringify(choice));
  const start = async () => {
    const registry = new ProviderRegistry({ definitions: definitions(overrides), settingsFile, preferredOrder: ORDER, initialProvider: "agy" });
    await registry.initialize();
    return registry;
  };
  const assertKept = registry => {
    assert.equal(registry.snapshot().currentModel, "agy:chosen");
    assert.ok(registry.snapshot().visionModels.includes("agy:seer"));
    assert.deepEqual(JSON.parse(readFileSync(settingsFile, "utf8")), choice);
  };

  for (listed of [null, ""]) assertKept(await start());

  installed = false; // no aparece al arrancar y, al prenderlo a mano, falla la lista
  const registry = await start();
  installed = true;
  await registry.setEnabled("agy", true);
  assertKept(registry);

  listed = "other\n"; // con una lista de verdad, el modelo que ya no existe se reemplaza
  assert.equal((await start()).snapshot().currentModel, "agy:default");
});

test("unknown saved provider keys are discarded", async (t) => {
  const { registry, settingsFile } = registryAt(t);
  writeFileSync(settingsFile, JSON.stringify({
    enabled: { agy: false, "claude-code": true, mystery: true },
    currentModel: "claude-code:claude-code-model",
  }));

  await registry.initialize();

  const saved = JSON.parse(readFileSync(settingsFile, "utf8"));
  assert.deepEqual(Object.keys(saved.enabled).sort(), [...ORDER].sort());
  assert.equal(Object.hasOwn(saved.enabled, "mystery"), false);
});

test("disabling a provider stops every owned client and removes its models", async (t) => {
  const clients = [];
  const { registry } = registryAt(t, {
    overrides: {
      agy: {
        createClient: async ({ role, model }) => {
          const client = {
            name: role,
            model,
            stopped: false,
            warmReplacementAlive: true,
            stop() { this.stopped = true; this.warmReplacementAlive = false; },
          };
          clients.push(client);
          return client;
        },
      },
    },
  });
  await registry.initialize();
  await registry.createClient("chat", "agy:agy-model");
  await registry.createClient("ahead", "agy:agy-model");

  await registry.setEnabled("agy", false);

  assert.equal(clients.length, 2);
  assert.equal(clients.every(client => client.stopped && !client.warmReplacementAlive), true);
  assert.deepEqual(registry.snapshot().models, []);
  assert.equal(registry.snapshot().providers.find(provider => provider.id === "agy").running, false);
  await assert.rejects(() => registry.createClient("chat", "agy:agy-model"), ProviderDisabledError);
});

test("a disabled provider is never selected as fallback", async (t) => {
  const { registry } = registryAt(t);
  await registry.initialize();
  await registry.setEnabled("claude-code", true);
  await registry.setEnabled("agy", false);

  assert.equal(registry.selectFallbackModel(null, "text"), "claude-code:claude-code-model");
  assert.equal(registry.selectFallbackModel("claude-code:claude-code-model", "text"), null);
});

test("registerClient subjects externally created roles to provider shutdown", async (t) => {
  const { registry } = registryAt(t);
  await registry.initialize();
  const client = { stopCalled: 0, stop() { this.stopCalled++; } };

  registry.registerClient("agy", client);
  await registry.stopProvider("agy");

  assert.equal(client.stopCalled, 1);
  assert.equal(registry.snapshot().providers.find(provider => provider.id === "agy").running, false);
});

test("releaseClient stops and forgets a replaced role without disabling its provider", async (t) => {
  const { registry } = registryAt(t);
  await registry.initialize();
  const client = { stopCalled: 0, stop() { this.stopCalled++; } };
  registry.registerClient("agy", client);

  await registry.releaseClient("agy", client);

  assert.equal(client.stopCalled, 1);
  assert.equal(registry.snapshot().providers.find(provider => provider.id === "agy").running, false);
  assert.equal(registry.snapshot().providers.find(provider => provider.id === "agy").enabled, true);
});

test("created clients carry normalized provider and model identity", async (t) => {
  const { registry } = registryAt(t);
  await registry.initialize();

  const client = await registry.createClient("chat", "agy:agy-model");

  assert.equal(client.providerId, "agy");
  assert.equal(client.modelId, "agy:agy-model");
});

test("an on-demand client is not reported as a running process until it has a child", async (t) => {
  const { registry } = registryAt(t, { initialProvider: "codex-cli" });
  await registry.initialize();
  const client = await registry.createClient("chat", "codex-cli:codex-cli-model");

  let provider = registry.snapshot().providers.find(item => item.id === "codex-cli");
  assert.equal(provider.running, false);
  assert.equal(provider.status, "listo bajo demanda");

  client.children = new Set([{}]);
  provider = registry.snapshot().providers.find(item => item.id === "codex-cli");
  assert.equal(provider.running, true);
  assert.equal(provider.status, "activo");
});

test("enabling rechecks a CLI that became available after startup", async (t) => {
  let installed = false;
  const { registry } = registryAt(t, {
    overrides: {
      opencode: { checkAvailable: async () => installed },
    },
  });
  await registry.initialize();
  installed = true;

  await registry.setEnabled("opencode", true);

  const provider = registry.snapshot().providers.find(item => item.id === "opencode");
  assert.equal(provider.available, true);
  assert.equal(provider.enabled, true);
  assert.deepEqual(provider.models, ["opencode:opencode-model"]);
});

test("the last enable or disable request wins when availability checks overlap", async (t) => {
  let checkCount = 0;
  let releaseCheck;
  let notifyCheckStarted;
  const checkStarted = new Promise(resolve => { notifyCheckStarted = resolve; });
  const delayedCheck = new Promise(resolve => { releaseCheck = resolve; });
  const { registry } = registryAt(t, {
    overrides: {
      opencode: {
        checkAvailable: async () => {
          checkCount++;
          if (checkCount === 1) return true;
          notifyCheckStarted();
          await delayedCheck;
          return true;
        },
      },
    },
  });
  await registry.initialize();

  const enabling = registry.setEnabled("opencode", true);
  const started = await Promise.race([
    checkStarted.then(() => true),
    new Promise(resolve => setTimeout(() => resolve(false), 50)),
  ]);
  if (!started) {
    releaseCheck();
    await enabling;
    assert.equal(checkCount, 2);
    return;
  }
  const disabling = registry.setEnabled("opencode", false);
  releaseCheck();
  await Promise.allSettled([enabling, disabling]);

  assert.equal(checkCount, 2);
  assert.equal(registry.snapshot().providers.find(provider => provider.id === "opencode").enabled, false);
});

test("disabling a provider interrupts its in-flight request", async (t) => {
  let rejectRun;
  const { registry } = registryAt(t, {
    overrides: {
      agy: {
        createClient: async ({ role, model }) => ({
          name: role,
          model,
          run: () => new Promise((_resolve, reject) => { rejectRun = reject; }),
          stop: () => rejectRun?.(new ProviderDisabledError("agy")),
        }),
      },
    },
  });
  await registry.initialize();
  const client = await registry.createClient("chat", "agy:agy-model");
  const running = client.run("hola");
  const interrupted = assert.rejects(running, ProviderDisabledError);

  await registry.setEnabled("agy", false);

  await interrupted;
});

test("disabling the active provider selects the first enabled provider in order", async (t) => {
  const { registry } = registryAt(t);
  await registry.initialize();
  await registry.setEnabled("opencode", true);
  await registry.setEnabled("claude-code", true);

  await registry.setEnabled("agy", false);

  assert.equal(registry.snapshot().currentModel, "claude-code:claude-code-model");
});

test("disabling every provider leaves NYRA in IA apagada state", async (t) => {
  const { registry } = registryAt(t);
  await registry.initialize();

  await registry.setEnabled("agy", false);

  assert.equal(registry.snapshot().currentModel, null);
  assert.equal(registry.snapshot().status, "IA apagada");
});

test("vision list skips text-only models of a vision provider", async (t) => {
  const { registry } = registryAt(t, {
    overrides: {
      agy: {
        discoverModels: async () => ["agy:gemini-4-neon-low", "agy:gpt-oss-120b-medium"],
        textOnlyModel: model => /gpt-oss/.test(model),
      },
    },
  });

  await registry.initialize();
  const state = registry.snapshot();

  assert.deepEqual(state.visionModels, ["agy:gemini-4-neon-low"]);
  assert.ok(state.models.includes("agy:gpt-oss-120b-medium")); // para charlar sigue disponible
});
