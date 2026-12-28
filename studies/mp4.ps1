# Turns an animated GIF's frames (written by mp4.py) into an MP4 with the encoder that ships with Windows.
param([string]$Folder, [string]$Out)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.Editing.MediaComposition, Windows.Media.Editing, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Editing.MediaClip, Windows.Media.Editing, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.StorageFolder, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media, ContentType = WindowsRuntime] | Out-Null
$ext = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' }
$one = ($ext | Where-Object { $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$two = ($ext | Where-Object { $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 2 -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2' })[0]
function Wait-One($op, $type) { $t = $one.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); $t.Result }
$c = New-Object Windows.Media.Editing.MediaComposition
$add = [System.Collections.Generic.ICollection[Windows.Media.Editing.MediaClip]].GetMethod('Add')
foreach ($line in Get-Content (Join-Path $Folder 'frames.txt')) {
  $name, $ms = $line.Split(' ')
  $f = Wait-One ([Windows.Storage.StorageFile]::GetFileFromPathAsync((Join-Path $Folder $name))) ([Windows.Storage.StorageFile])
  $clip = Wait-One ([Windows.Media.Editing.MediaClip]::CreateFromImageFileAsync($f, [TimeSpan]::FromMilliseconds([int]$ms))) ([Windows.Media.Editing.MediaClip])
  $add.Invoke($c.Clips, @($clip)) | Out-Null
}
$dir = Wait-One ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync((Split-Path $Out))) ([Windows.Storage.StorageFolder])
$file = Wait-One ($dir.CreateFileAsync((Split-Path $Out -Leaf), [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$p = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD1080p)
$p.Video.Width = 1920; $p.Video.Height = 1080; $p.Video.Bitrate = 8000000
$t = $two.MakeGenericMethod([Windows.Media.Transcoding.TranscodeFailureReason], [double]).Invoke($null, @($c.RenderToFileAsync($file, [Windows.Media.Editing.MediaTrimmingPreference]::Precise, $p)))
$t.Wait(); "$Out $($t.Result)"
