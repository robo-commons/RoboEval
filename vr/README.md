# Docker Ubuntu based SteamVR
An example of Steam and SteamVR working within an Ubuntu Docker container

## Requirements
Make sure that you have `nvidia-container-toolkit` installed.

Follow this guide to install `nvidia-container-toolkit`:
https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

## Building
Build container with:
```bash
make dev
```
Enter container with:
```bash
docker exec -it --privileged steamvr_dev_<user>_<branch> bash
```

## Running First time
### Setup Steam and SteamVR
1. Open steam (running `steam` in the container) and login to steam. Install SteamVR.
2. Install beta version of SteamVR from the **Betas** settings section:

    <img src="../doc/images/demo_recorder/steamvr_betas.png" height=180>
3. Close steam interface, and launch SteamVR running `steamvr` (alias for `$HOME/.steam/debian-installation/steamapps/common/SteamVR/bin/vrmonitor.sh`)
4. Set default runtime to OpenXR and perform room calibration.
5. Launch the following code as usual, takes about 5 minutes, controllers load last.

### Setup conda environment to run in VR
 - Navigate to `/home/${USER}/bigym/`
 - Activate bigym conda environments: `conda activate bigym`
 - Install dependencies: `pip install -e ".[dev]"`
 - Run demo recorder: `python tools/demo_recorder/main.py`

