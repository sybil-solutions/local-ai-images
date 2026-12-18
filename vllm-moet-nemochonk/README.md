# vllm-moet-nemochonk

Native `sm_120` vLLM-Moet image for `mistralai/NemoChonk-Flash-422B-A24B-Preview` (Mistral 5 Flash, `MistralLarge5ForConditionalGeneration`) on 4x RTX PRO 6000 Blackwell (96 GB, TP=4, 1M context, MTP k=3 with lossless NVFP4 draft `lm_head`, Pixtral vision).

Built from `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`, `mistral/Mistral5-NemoChonk-Preview@16916ca8d880`, and `kacper-daftcode/vLLM-Moet@7d7957341786` (`nemochonk-r8`).
