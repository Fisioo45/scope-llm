#!/bin/sh
# Downloads the public traces into raw*/ (total about 2.3 GB on disk; the Copilot archives, 2.7 GB, are streamed and deleted).
set -e; cd "$(dirname "$0")"; mkdir -p raw raw_azure raw_ghcp raw_lmm
HF=https://huggingface.co/datasets/lzzmm/BurstGPT/resolve/main/data
[ -f raw/BurstGPT_1.csv ] || curl -L -o raw/BurstGPT_1.csv $HF/BurstGPT_1.csv
[ -f raw/BurstGPT_2.csv ] || curl -L -o raw/BurstGPT_2.csv $HF/BurstGPT_2.csv
[ -f raw/BurstGPT_3.csv ] || curl -L -o raw/BurstGPT_3.csv https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv
AZ=https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024
[ -f raw_azure/az2024_code.csv ] || curl -L -o raw_azure/az2024_code.csv $AZ/AzureLLMInferenceTrace_code_1week.csv
[ -f raw_azure/az2024_conv.csv ] || curl -L -o raw_azure/az2024_conv.csv $AZ/AzureLLMInferenceTrace_conv_1week.csv
[ -f raw_lmm/lmm.csv.gz ] || curl -L -o raw_lmm/lmm.csv.gz https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLMMInferenceTrace_multimodal.csv.gz
echo "Copilot agent trace: downloaded and reduced day by day by scope/ghcp_extract.py"
