<#
.SYNOPSIS
  Create, SSH into, stop, or delete a GCP GPU VM for llm-lab.
.EXAMPLE
  # 1) Create a Spot L4 (24GB VRAM) VM
  .\infra\gcp\create_vm.ps1 -Action create -ProjectId my-gcp-project -Zone us-central1-a -Spot

  # 2) Print SSH config for VS Code Remote-SSH
  .\infra\gcp\create_vm.ps1 -Action ssh-config -ProjectId my-gcp-project -Zone us-central1-a

  # 3) Stop VM when done (stops GPU billing; disk remains)
  .\infra\gcp\create_vm.ps1 -Action stop -ProjectId my-gcp-project -Zone us-central1-a

  # 4) Delete VM completely (stops all billing)
  .\infra\gcp\create_vm.ps1 -Action delete -ProjectId my-gcp-project -Zone us-central1-a
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("create", "start", "stop", "delete", "ssh", "ssh-config")]
    [string]$Action,

    [Parameter(Mandatory = $true)]
    [string]$ProjectId,

    [string]$InstanceName = "llm-lab-gpu",
    [string]$Zone = "us-central1-a",
    [string]$MachineType = "g2-standard-8",  # 1x NVIDIA L4 (24GB VRAM), 8 vCPU, 32GB RAM
    [int]$BootDiskSizeGb = 150,
    [switch]$Spot
)

$ErrorActionPreference = "Stop"

switch ($Action) {
    "create" {
        $argsList = @(
            "compute", "instances", "create", $InstanceName,
            "--project=$ProjectId",
            "--zone=$Zone",
            "--machine-type=$MachineType",
            "--maintenance-policy=TERMINATE",
            "--image-family=pytorch-latest-gpu",
            "--image-project=deeplearning-platform-release",
            "--boot-disk-size=${BootDiskSizeGb}GB",
            "--boot-disk-type=pd-balanced",
            "--metadata=install-nvidia-driver=True"
        )
        if ($Spot) {
            $argsList += @("--provisioning-model=SPOT", "--instance-termination-action=STOP")
        }
        Write-Host "Creating GCP GPU VM '$InstanceName' ($MachineType, Spot=$Spot) in $Zone..."
        & gcloud @argsList
        Write-Host "`nNext steps on the VM:"
        Write-Host "  1) Connect via SSH: .\infra\gcp\create_vm.ps1 -Action ssh -ProjectId $ProjectId -Zone $Zone"
        Write-Host "  2) Clone your repo & run: bash infra/bootstrap.sh"
    }
    "start" {
        & gcloud compute instances start $InstanceName --project=$ProjectId --zone=$Zone
    }
    "stop" {
        & gcloud compute instances stop $InstanceName --project=$ProjectId --zone=$Zone
    }
    "delete" {
        & gcloud compute instances delete $InstanceName --project=$ProjectId --zone=$Zone
    }
    "ssh" {
        & gcloud compute ssh $InstanceName --project=$ProjectId --zone=$Zone
    }
    "ssh-config" {
        & gcloud compute config-ssh --project=$ProjectId
        Write-Host "SSH config updated (~/.ssh/config). In VS Code, open Remote-SSH and connect to: $InstanceName.$Zone.$ProjectId"
    }
}
