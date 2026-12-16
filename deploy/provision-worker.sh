#!/bin/bash
# @file    provision-worker.sh
#          Worker machine, step 2 of 2 (after the driver reboot): installs dcp-worker from Distributive's apt
#          repository with one sandbox, joins your compute group only (not the public one), and allows the
#          internal data server so sandboxes can fetch the model and data from inside the network.
#          Usage: DCP_JOIN_KEY=... DCP_JOIN_SECRET=... DATA_SERVER=http://10.0.0.5:8000 \
#                 PAYMENT_ADDRESS=0x... deploy/provision-worker.sh
# @author  Dan Desjardins
# @date    2026-12-04
set -euo pipefail
: "${DCP_JOIN_KEY:?set DCP_JOIN_KEY}" "${DCP_JOIN_SECRET:?set DCP_JOIN_SECRET}" "${DATA_SERVER:?set DATA_SERVER}" "${PAYMENT_ADDRESS:?set PAYMENT_ADDRESS}"
export DEBIAN_FRONTEND=noninteractive

sudo mkdir -p /etc/systemd/system/dcp-worker.service.d
printf '[Service]\nExecStart=\nExecStart="/opt/dcp/bin/dcp-worker.sh" --output=console --no-global --max-sandboxes=1\n' \
  | sudo tee /etc/systemd/system/dcp-worker.service.d/no-global.conf > /dev/null
SETUP=$(curl -fsS https://apt.distributive.network/apt-setup.sh) \
  || { echo "could not download apt-setup.sh from apt.distributive.network (see the curl error above)" >&2; exit 1; }
bash <<< "$SETUP"
sudo -E apt-get install -y -qq dcp-worker
sudo systemctl stop dcp-worker

H=$(getent passwd dcp | cut -d: -f6)
sudo -u dcp mkdir -p "$H/.dcp/dcp-worker"
sudo -u dcp tee "$H/.dcp/dcp-worker/dcp-config.js" > /dev/null <<CFG
{
  worker: {
    computeGroups: [ { joinKey: "$DCP_JOIN_KEY", joinSecret: "$DCP_JOIN_SECRET" } ],
    allowOrigins: {
      fetchWorkFunctions: [ dcpConfig.scheduler.location.origin ],
      fetchArguments:     [ dcpConfig.scheduler.location.origin ],
      fetchData:          [ dcpConfig.scheduler.location.origin ],
      sendResults:        [ dcpConfig.scheduler.location.origin ],
      any:                [ "$DATA_SERVER" ],
    },
    utilization: { cpu: 1.0, gpu: 1.0 },
    paymentAddress: "$PAYMENT_ADDRESS",
  },
}
CFG
sudo systemctl daemon-reload
sudo systemctl start dcp-worker
echo "dcp-worker $(dpkg -l dcp-worker | tail -1 | awk '{print $3}') running; GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
