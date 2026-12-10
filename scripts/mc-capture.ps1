# Captura la ventana de Minecraft (aunque esté tapada por otras) y la guarda en JPG.
# Uso: powershell -File scripts/mc-capture.ps1 <salida.jpg>
# PrintWindow con PW_RENDERFULLCONTENT (2) copia también lo que dibuja OpenGL; minimizada no hay imagen.
param([Parameter(Mandatory)] [string] $Out)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class McWin {
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
  public struct RECT { public int Left, Top, Right, Bottom; }
}
"@
$p = Get-Process javaw, java -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -match 'Minecraft' } | Select-Object -First 1
if (-not $p) { Write-Error "no hay ventana de Minecraft"; exit 2 }
$h = $p.MainWindowHandle
if ([McWin]::IsIconic($h)) { Write-Error "Minecraft está minimizado"; exit 3 }
$r = New-Object McWin+RECT
[void][McWin]::GetClientRect($h, [ref]$r)
$w = $r.Right - $r.Left; $hh = $r.Bottom - $r.Top
if ($w -lt 100 -or $hh -lt 100) { Write-Error "ventana muy chica"; exit 4 }
$bmp = New-Object System.Drawing.Bitmap $w, $hh
$g = [System.Drawing.Graphics]::FromImage($bmp)
$dc = $g.GetHdc()
[void][McWin]::PrintWindow($h, $dc, 3) # 1 = solo el área cliente + 2 = contenido de GPU
$g.ReleaseHdc($dc); $g.Dispose()
# a 1280 de ancho como las demás capturas de la visión
$scale = [Math]::Min(1, 1280 / $w)
$small = New-Object System.Drawing.Bitmap ([int]($w * $scale)), ([int]($hh * $scale))
$g2 = [System.Drawing.Graphics]::FromImage($small)
$g2.DrawImage($bmp, 0, 0, $small.Width, $small.Height); $g2.Dispose(); $bmp.Dispose()
$small.Save($Out, [System.Drawing.Imaging.ImageFormat]::Jpeg); $small.Dispose()
