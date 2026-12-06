# Saves chosen pages of a .docx as PNG images (via Word's page metafiles), for checking the layout.
#   powershell -File word_page_images.ps1 -Path report.docx -OutDir folder -Pages 1,2,40
param([Parameter(Mandatory = $true)][string]$Path, [Parameter(Mandatory = $true)][string]$OutDir,
      [Parameter(Mandatory = $true)][int[]]$Pages)
Add-Type -AssemblyName System.Drawing
New-Item -ItemType Directory -Force $OutDir | Out-Null
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Path, $false, $true)
    $doc.ActiveWindow.View.Type = 3   # print layout
    $pane = $doc.ActiveWindow.Panes(1)
    foreach ($n in $Pages) {
        $bits = $pane.Pages.Item($n).EnhMetaFileBits
        $ms = New-Object System.IO.MemoryStream(, [byte[]]$bits)
        $mf = New-Object System.Drawing.Imaging.Metafile($ms)
        $w = 1100; $h = [int]($w * $mf.Height / $mf.Width)
        $bmp = New-Object System.Drawing.Bitmap($w, $h)
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.Clear([System.Drawing.Color]::White)
        $g.SmoothingMode = "HighQuality"; $g.TextRenderingHint = "AntiAliasGridFit"
        $g.DrawImage($mf, 0, 0, $w, $h)
        $out = Join-Path $OutDir ("page_{0:D3}.png" -f $n)
        $bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
        $g.Dispose(); $bmp.Dispose(); $mf.Dispose(); $ms.Dispose()
        Write-Output $out
    }
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
