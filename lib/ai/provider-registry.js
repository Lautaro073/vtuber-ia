import { readFile, rename, writeFile } from "node:fs/promises";

import { normalizeModelId, parseModelId } from "./model-catalog.js";

export class ProviderDisabledError extends Error {
  constructor(providerId) {
    super(`Proveedor desactivado: ${providerId}`);
    this.name = "ProviderDisabledError";
    this.providerId = providerId;
  }
}

export class ProviderRegistry {
  constructor({ definitions, settingsFile, preferredOrder, initialProvider = "agy", initialModel = null }) {
    this.definitions = new Map(definitions.map(definition => [definition.id, definition]));
    this.settingsFile = settingsFile;
    this.preferredOrder = preferredOrder;
    this.initialProvider = initialProvider;
    this.initialModel = initialModel;
    this.states = new Map();
    this.currentModel = null;
    this.awaitedModel = null; // modelo elegido que esta sesión no usa (falta su CLI, o falló y NYRA pasó a otro): se guarda este, no el reemplazo
    this.visionModel = null; // elegido en el panel; se valida al armar la visión
    this.persistQueue = Promise.resolve();
  }

  async initialize() {
    let saved = null;
    try { saved = JSON.parse(await readFile(this.settingsFile, "utf8")); } catch { }

    for (const id of this.preferredOrder) {
      const definition = this.definitions.get(id);
      if (!definition) continue;
      let available = false;
      let error = null;
      try { available = await definition.checkAvailable(); } catch (reason) { error = reason?.message || String(reason); }
      const chosen = !!saved?.enabled?.[id];
      this.states.set(id, {
        definition,
        available,
        chosen, // lo que se guarda; enabled es lo que anda en esta sesión
        enabled: chosen && available,
        models: [],
        error,
        clients: new Set(),
        revision: 0,
      });
      if (chosen && !available && saved.currentModel?.startsWith?.(`${id}:`)) this.awaitedModel = saved.currentModel;
    }

    if (!saved) {
      const preferred = this.states.get(this.initialProvider);
      const selected = preferred?.available ? preferred : this._orderedStates().find(state => state.available);
      if (!selected) return this.snapshot(); // sin ningún CLI a la vista no se guarda "todo apagado": el próximo arranque elige de nuevo
      selected.enabled = selected.chosen = true;
    }

    for (const state of this._orderedStates()) {
      if (!state.enabled || !state.available) continue;
      try { state.models = await this._discoverModels(state, saved?.currentModel, saved?.visionModel); }
      catch (reason) { state.error = reason?.message || String(reason); }
    }

    this.visionModel = saved?.visionModel || null;
    this.currentModel = this._validCurrentModel(saved?.currentModel || this.initialModel)
      || this._firstEnabledModel("text");
    await this._persist();
    return this.snapshot();
  }

  _orderedStates() {
    return this.preferredOrder.map(id => this.states.get(id)).filter(Boolean);
  }

  // Si la lista falla o viene vacía llega solo el predeterminado: eso no prueba que los modelos elegidos ya no existan
  async _discoverModels(state, ...chosen) {
    const models = await state.definition.discoverModels();
    if (models.length > 1) return models;
    return [...new Set([...models, ...chosen.filter(model => String(model).startsWith(`${state.definition.id}:`))])];
  }

  _validCurrentModel(modelId) {
    if (!modelId) return null;
    let normalized;
    try { normalized = normalizeModelId(modelId); } catch { return null; }
    const { providerId } = parseModelId(normalized);
    const state = this.states.get(providerId);
    return state?.enabled && state.available && state.models.includes(normalized) ? normalized : null;
  }

  // Modelos de un proveedor que sirven para esa capacidad (ej: gpt-oss viene por agy pero no ve imágenes)
  _modelsFor(state, capability) {
    return capability === "vision" && state.definition.textOnlyModel
      ? state.models.filter(model => !state.definition.textOnlyModel(model))
      : state.models;
  }

  _firstEnabledModel(capability) {
    for (const state of this._orderedStates()) {
      if (!state.enabled || !state.available || !state.definition.capabilities.includes(capability)) continue;
      const [first] = this._modelsFor(state, capability);
      if (first) return first;
    }
    return null;
  }

  async _persist() {
    const save = async () => {
      const enabled = Object.fromEntries(this._orderedStates().map(state => [state.definition.id, state.chosen]));
      const data = JSON.stringify({ enabled, currentModel: this.awaitedModel || this.currentModel, visionModel: this.visionModel }, null, 2) + "\n";
      const temporary = `${this.settingsFile}.tmp`;
      await writeFile(temporary, data);
      await rename(temporary, this.settingsFile);
    };
    this.persistQueue = this.persistQueue.then(save, save);
    return this.persistQueue;
  }

  async rememberVisionModel(modelId) {
    this.visionModel = modelId;
    await this._persist();
  }

  async setEnabled(providerId, enabled) {
    const state = this.states.get(providerId);
    if (!state) throw new Error(`Proveedor desconocido: ${providerId}`);
    const revision = ++state.revision;
    if (enabled) {
      try {
        const available = await state.definition.checkAvailable();
        if (state.revision !== revision) return this.snapshot();
        state.available = !!available;
        state.error = available ? null : `Proveedor no encontrado: ${providerId}`;
        if (!available) {
          state.enabled = false;
          throw new Error(state.error);
        }
        state.models = await this._discoverModels(state, this.awaitedModel || this.currentModel, this.visionModel);
        if (state.revision !== revision) return this.snapshot();
        state.enabled = state.chosen = true;
        await state.definition.onEnable?.();
      } catch (reason) {
        if (state.revision !== revision) return this.snapshot();
        state.available = false;
        state.enabled = false; // chosen no cambia: que falle el CLI no es apagarlo, y no hay nada que guardar
        state.error = reason?.message || String(reason);
        throw reason;
      }
    } else {
      state.enabled = state.chosen = false;
      await this.stopProvider(providerId);
      await state.definition.onDisable?.();
    }
    if (this.awaitedModel?.startsWith(`${providerId}:`)) { // volvió su CLI o lo apagaron a mano: ya no se espera
      this.currentModel = this._validCurrentModel(this.awaitedModel) || this.currentModel;
      this.awaitedModel = null;
    }
    if (!this._validCurrentModel(this.currentModel))
      this.currentModel = this._validCurrentModel(this.awaitedModel) || this._firstEnabledModel("text");
    await this._persist();
    return this.snapshot();
  }

  // automatic: lo cambió NYRA porque otro modelo falló, no la persona: se usa, pero se sigue guardando el elegido
  async setCurrentModel(modelId, { automatic = false } = {}) {
    const normalized = normalizeModelId(modelId);
    const { providerId } = parseModelId(normalized);
    const state = this.states.get(providerId);
    if (!state) throw new Error(`Proveedor desconocido: ${providerId}`);
    if (!state.enabled || !state.available) throw new ProviderDisabledError(providerId);
    if (!state.models.includes(normalized)) throw new Error(`Modelo no disponible: ${normalized}`);
    this.awaitedModel = automatic ? this.awaitedModel || this.currentModel : null;
    this.currentModel = normalized;
    await this._persist();
    return this.snapshot();
  }

  registerClient(providerId, client) {
    const state = this.states.get(providerId);
    if (!state?.enabled) {
      client?.stop?.();
      throw new ProviderDisabledError(providerId);
    }
    state.clients.add(client);
    return client;
  }

  async createClient(role, modelId, options = {}) {
    const { providerId, model } = parseModelId(normalizeModelId(modelId));
    const state = this.states.get(providerId);
    if (!state?.enabled) throw new ProviderDisabledError(providerId);
    const revision = state.revision;
    const client = await state.definition.createClient({ role, model, modelId, options });
    if (!state.enabled || state.revision !== revision) {
      await client?.stop?.();
      throw new ProviderDisabledError(providerId);
    }
    client.providerId = providerId;
    client.modelId = normalizeModelId(modelId);
    return this.registerClient(providerId, client);
  }

  async releaseClient(providerId, client) {
    const state = this.states.get(providerId);
    if (!state) throw new Error(`Proveedor desconocido: ${providerId}`);
    state.clients.delete(client);
    await client?.stop?.();
  }

  selectFallbackModel(excludedModelId = null, capability = "text") {
    for (const state of this._orderedStates()) {
      if (!state.enabled || !state.available || !state.definition.capabilities.includes(capability)) continue;
      const model = this._modelsFor(state, capability).find(candidate => candidate !== excludedModelId);
      if (model) return model;
    }
    return null;
  }

  async stopProvider(providerId) {
    const state = this.states.get(providerId);
    if (!state) throw new Error(`Proveedor desconocido: ${providerId}`);
    const clients = [...state.clients];
    state.clients.clear();
    await Promise.allSettled(clients.map(client => client?.stop?.()));
  }

  async stopAll() {
    await Promise.all(this.preferredOrder.filter(id => this.states.has(id)).map(id => this.stopProvider(id)));
  }

  snapshot() {
    const providers = this._orderedStates().map(state => {
      const running = [...state.clients].some(client => client?.children?.size > 0);
      const status = !state.available ? "no encontrado"
        : !state.enabled ? "apagado"
          : running ? "activo"
            : state.definition.onDemand ? "listo bajo demanda" : "listo";
      return {
        id: state.definition.id,
        label: state.definition.label,
        enabled: state.enabled,
        available: state.available,
        running,
        status,
        error: state.error,
        models: [...state.models],
      };
    });
    const models = providers.filter(provider => provider.enabled && provider.available).flatMap(provider => provider.models);
    const visionModels = this._orderedStates()
      .filter(state => state.enabled && state.available && state.definition.capabilities.includes("vision"))
      .flatMap(state => this._modelsFor(state, "vision"));
    return {
      providers,
      models,
      visionModels,
      currentModel: this.currentModel,
      status: this.currentModel ? "activo" : "IA apagada",
    };
  }
}
