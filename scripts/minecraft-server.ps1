# Servidor de Minecraft local para que NYRA juegue (solo en esta PC: server-ip=127.0.0.1, sin puertos abiertos)
# Primera vez: aceptar la EULA de Minecraft (https://aka.ms/MinecraftEULA) poniendo eula=true en minecraft\eula.txt
Set-Location (Join-Path $PSScriptRoot "..\minecraft")
java -Xms1G -Xmx1536M -jar paper.jar --nogui
