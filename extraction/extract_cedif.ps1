# Extracts the S&P 500 (SECID 108105) rows from the monthly IvyDB US zip files at CEDIF.
# Run on the CEDIF computer in PowerShell. Written with Claude (Anthropic).
#   .\extract_cedif.ps1 -src "FOLDER_WITH_THE_ZIPS" -dst "OUTPUT_FOLDER"
# Then copy the four output files plus IVYSECURD.zip into data/raw/.
param([string]$src, [string]$dst, [string]$secid = "108105")
$tmp = "$env:TEMP\ivy_tmp"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$types = @(
    @{ prefix = "IVYSECPR"; out = "IVYSECPR_SPX_ALL.txt"; filter = $true  },   # prices
    @{ prefix = "IVYIDXDV"; out = "IVYIDXDV_SPX_ALL.txt"; filter = $true  },   # dividend yield
    @{ prefix = "IVYVSURF"; out = "IVYVSURF_SPX_ALL.txt"; filter = $true  },   # volatility surface
    @{ prefix = "IVYZEROC"; out = "IVYZEROC_ALL.txt";     filter = $false }    # zero curve
)
foreach ($t in $types) {
    $out = Join-Path $dst $t.out
    Remove-Item $out -ErrorAction SilentlyContinue
    foreach ($f in Get-ChildItem $src -Recurse -File -Filter "$($t.prefix)*.zip" | Sort-Object Name) {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
        [System.IO.Compression.ZipFile]::ExtractToDirectory($f.FullName, $tmp)
        foreach ($txt in Get-ChildItem $tmp -File) {
            if ($t.filter) { findstr /B $secid $txt.FullName | Add-Content $out -Encoding ascii }
            else           { Get-Content $txt.FullName       | Add-Content $out -Encoding ascii }
        }
        Write-Host "$($f.Name) ok"
    }
}
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
