# Opens a report .docx in Word (hidden), updates ONLY the Table of Contents and
# the List of Figures / List of Tables (not the reference list), prints the page
# each chapter starts on, and saves it. The input file must not be open in Word.
#
#   powershell -File evaluation\report\word_update_fields.ps1 -Path "C:\...\report.docx"
param([Parameter(Mandatory = $true)][string]$Path)

$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Path, $false, $false, $false)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    foreach ($tof in $doc.TablesOfFigures) { $tof.Update() }
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)   # wdStatisticPages
    Write-Output "TOC count: $($doc.TablesOfContents.Count); figure/table lists: $($doc.TablesOfFigures.Count); pages: $pages"
    foreach ($p in $doc.Paragraphs) {
        $style = $p.Style.NameLocal
        if ($style -eq "H1") {
            $text = ($p.Range.Text -replace "[\r\n\v\x07]", " ").Trim()
            $page = $p.Range.Information(3)   # wdActiveEndAdjustedPageNumber
            $abs = $p.Range.Information(1)    # wdActiveEndPageNumber (absolute)
            Write-Output ("H1 | {0} | page label {1} | absolute page {2}" -f $text, $page, $abs)
        }
    }
    $doc.Save()
    $doc.Close()
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
