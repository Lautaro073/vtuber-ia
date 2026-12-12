# Servidor de Minecraft local para que NYRA juegue (solo en esta PC: server-ip=127.0.0.1, sin puertos abiertos)
# Primera vez: aceptar la EULA de Minecraft (https://aka.ms/MinecraftEULA) poniendo eula=true en minecraft\eula.txt
# -World live = el mundo del directo (por defecto); -World prueba = el de pruebas offline (NYRA con MC_MEMORY_FILE=nyra_minecraft_prueba.json)
param([string]$World = "live")
Set-Location (Join-Path $PSScriptRoot "..\minecraft")
Write-Host "Mundo: $World"
java -Xms1G -Xmx1536M -jar paper.jar --nogui --level-name $World
