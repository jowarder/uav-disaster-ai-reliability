$ErrorActionPreference = 'Stop'
$folder = Join-Path $PSScriptRoot 'RescueNet'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
foreach ($article in 22826369, 22826459, 22825511) {
    $entry = Invoke-RestMethod "https://api.figshare.com/v2/articles/$article"
    $file = $entry.files[0]
    if ($file.name -notmatch '^segmentation-(train|validation|test)set\.zip$') { throw 'Unexpected Figshare file name' }
    $path = Join-Path $folder $file.name
    Write-Host "Checking $path"
    if (!(Test-Path -LiteralPath $path) -or (Get-Item -LiteralPath $path).Length -lt $file.size) {
        curl.exe --fail --location --retry 5 --continue-at - --output $path $file.download_url
        if ($LASTEXITCODE -ne 0) { throw "Download interrupted. Run the script again to resume." }
    }
    if ((Get-Item -LiteralPath $path).Length -ne $file.size -or (Get-FileHash -LiteralPath $path -Algorithm MD5).Hash -ne $file.computed_md5) {
        throw "Verification failed. Move $path aside before retrying."
    }
    Write-Host "Verified $path"
}
