# Write a file list (relpath,bytes) of all panoramas, for a file-name-only audit elsewhere.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\windows\list_panoramas.ps1 -PanoDir "D:\baidu_svi\panoramas"
param(
    [Parameter(Mandatory = $true)][string]$PanoDir,
    [string]$Out = (Join-Path $HOME "Desktop\pano_filelist.csv")
)
$root = (Resolve-Path $PanoDir).Path.TrimEnd('\')
$writer = [System.IO.StreamWriter]::new($Out, $false, [System.Text.UTF8Encoding]::new($false))
$writer.WriteLine("relpath,bytes")
$n = 0
foreach ($f in [System.IO.Directory]::EnumerateFiles($root, "*.jpg", [System.IO.SearchOption]::AllDirectories)) {
    $writer.WriteLine(('"{0}",{1}' -f $f.Substring($root.Length + 1), ([System.IO.FileInfo]::new($f)).Length))
    $n++
}
$writer.Close()
Write-Host "Listed $n files -> $Out"
