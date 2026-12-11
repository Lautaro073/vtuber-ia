@echo off
chcp 65001 >nul
title NYRA - Menu
set "NYRA_DIR=C:\Users\El Yisus Pai\Desktop\Proyectos\vtuverIA\vtuber-ia"

:menu
cls
echo ==========================================
echo              NYRA - Menu
echo ==========================================
echo.
echo   1. Prender NYRA (server + panel)
echo   2. Prender tunel de Cloudflare (nyraia.qzz.io)
echo   3. NYRA en Discord solo escuchando (para el log, sin stream)
echo   4. Prender NYRA + tunel (todo para el directo)
echo   5. agy modo NYRA: apagar plugins y MCP (responde mas rapido)
echo   6. agy: volver a prender los plugins y MCP de antes
echo   7. Hacer clips del live (deja 1 video en D:\nyra-autoclips\input)
echo   8. NYRA responde comentarios de TikTok (la 1ra vez pide autorizar)
echo   9. Prender el server de Minecraft (para que NYRA juegue)
echo   0. Salir
echo.
echo  Cada opcion se abre en su propia ventana. Para apagarla, cerra esa ventana.
echo  Ojo: la 3 no va junto con la 1 (las dos usan el mismo bot de Discord).
echo.
set "op="
set /p "op=Elegi una opcion: "

if "%op%"=="1" goto nyra
if "%op%"=="2" goto tunel
if "%op%"=="3" goto escucha
if "%op%"=="4" goto todo
if "%op%"=="5" goto agy_off
if "%op%"=="6" goto agy_on
if "%op%"=="7" goto clips
if "%op%"=="8" goto tiktok
if "%op%"=="9" goto minecraft
if "%op%"=="0" exit /b
goto menu

:nyra
rem --watch: se reinicia solo cuando cambia el codigo (no con los .json de memoria ni el .env)
start "NYRA - Server" /d "%NYRA_DIR%" cmd /k node --watch server.js
rem esperar a que levante antes de abrir el panel
timeout /t 6 /nobreak >nul
start "" "http://localhost:3000/panel"
goto menu

:tunel
start "NYRA - Tunel" cmd /k cloudflared tunnel run
goto menu

:escucha
rem Puerto aparte para no chocar con el server del directo; sin promos, datos ni busquedas
start "NYRA - Solo escucha Discord" /d "%NYRA_DIR%" cmd /k "set PORT=3005&& set NYRA_SOLO_ESCUCHA=1&& set PROMO_MINUTES=0&& set IDLE_FACT_SECONDS=0&& set NYRA_RESEARCH=0&& node server.js"
goto menu

:todo
start "NYRA - Server" /d "%NYRA_DIR%" cmd /k node --watch server.js
start "NYRA - Tunel" cmd /k cloudflared tunnel run
timeout /t 6 /nobreak >nul
start "" "http://localhost:3000/panel"
goto menu

:agy_off
start "agy - modo NYRA" powershell -NoProfile -ExecutionPolicy Bypass -NoExit -File "%NYRA_DIR%\scripts\agy-nyra.ps1"
goto menu

:agy_on
start "agy - restaurar extras" powershell -NoProfile -ExecutionPolicy Bypass -NoExit -File "%NYRA_DIR%\scripts\agy-nyra.ps1" -Restaurar
goto menu

:clips
rem Transcribe el live (usa la GPU ~5 min por hora: no durante un directo) y despues Claude elige y edita los clips
start "NYRA - AutoClips" /d "D:\nyra-autoclips" cmd /k "node tools\prepare.mjs && claude "Hay un live nuevo preparado. Segui CLAUDE.md y hace los clips.""
goto menu

:tiktok
start "NYRA - Comentarios TikTok" /d "%NYRA_DIR%" cmd /k node scripts\tiktok-comentarios.mjs
goto menu

:minecraft
rem Paper 1.21.4 local (solo esta PC). Para apagarlo bien: escribir "stop" en esa ventana
start "NYRA - Minecraft" powershell -NoProfile -ExecutionPolicy Bypass -NoExit -File "%NYRA_DIR%\scripts\minecraft-server.ps1"
goto menu
