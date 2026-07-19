#Requires -RunAsAdministrator
# Permanently enable the OpenSSH Server on this machine (GODA).
$ErrorActionPreference = 'Stop'
$log = 'C:\Users\Gregor\enable-ssh-server.log'
Start-Transcript -Path $log -Force | Out-Null
try {
    Write-Output "=== Enable OpenSSH Server on $env:COMPUTERNAME ($(Get-Date)) ==="

    # 1. Install the OpenSSH.Server capability if it isn't already
    $cap = Get-WindowsCapability -Online | Where-Object { $_.Name -like 'OpenSSH.Server*' }
    Write-Output ("OpenSSH.Server capability state: " + $cap.State)
    if ($cap.State -ne 'Installed') {
        Write-Output "Installing OpenSSH.Server ..."
        Add-WindowsCapability -Online -Name $cap.Name | Out-Null
        Write-Output "Installed."
    } else {
        Write-Output "Already installed."
    }

    # 2. sshd + ssh-agent: automatic startup, start now
    Set-Service -Name sshd      -StartupType Automatic
    Start-Service -Name sshd
    Set-Service -Name 'ssh-agent' -StartupType Automatic
    Start-Service -Name 'ssh-agent'

    # 3. Firewall: allow inbound TCP 22
    if (-not (Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' `
            -DisplayName 'OpenSSH Server (sshd)' -Enabled True `
            -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Any | Out-Null
        Write-Output "Firewall rule created (TCP 22 inbound)."
    } else {
        Enable-NetFirewallRule -Name 'OpenSSH-Server-In-TCP'
        Write-Output "Firewall rule already present (ensured enabled)."
    }

    # 4. Default shell for incoming SSH sessions -> PowerShell
    if (-not (Test-Path 'HKLM:\SOFTWARE\OpenSSH')) { New-Item -Path 'HKLM:\SOFTWARE\OpenSSH' -Force | Out-Null }
    New-ItemProperty -Path 'HKLM:\SOFTWARE\OpenSSH' -Name DefaultShell `
        -Value 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -PropertyType String -Force | Out-Null
    Write-Output "Default SSH shell set to PowerShell."

    # 5. Report final state
    Write-Output "---- sshd service ----"
    Get-Service sshd | Select-Object Name,Status,StartType | Format-List
    Write-Output "---- listening on :22 ----"
    Get-NetTCPConnection -LocalPort 22 -State Listen -ErrorAction SilentlyContinue |
        Select-Object LocalAddress,LocalPort,State | Format-Table -AutoSize
    Write-Output "=== DONE ==="
}
catch {
    Write-Output ("ERROR: " + $_.Exception.Message)
}
finally {
    Stop-Transcript | Out-Null
}
