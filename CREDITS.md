# Credits

If we have missed or misdescribed anyone's work, open an issue and we will correct it.

| Source | Licence | What this build takes from it |
|---|---|---|
| [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT | The model, the DSpark drafter and the Engram design |
| [Avifenesh](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) and [drinkme](https://github.com/avifenesh/drinkme/tree/81b99921c5c4a6fc129dd4104ff96f83fa7b2c50/recipes/deepseek-1214-spark) | MIT (weights), Apache-2.0 (recipe) | The EXL3 routed experts and their layout. The packer reads that format |
| [Rivet Philbot, philbert440/deepseek-v4.1-v100](https://github.com/philbert440/deepseek-v4.1-v100/blob/62af69d4247c154f0e2e970c861717e04a28bbd6/csrc/sm70_turbomind/ops/exl3_moe_sm70.cu) | Apache-2.0 | The Volta EXL3 implementation that all four EXL3 kernels here derive from, and the fused prefill attention kernel (`kernels/sparse_prefill`) |
| [LibertAIDAI](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) @ `cfb4d6fa` | MIT | The checkpoint the dense weights, the Engram tables and the drafter are converted from |
| [ggml, in llama.cpp](https://github.com/ggml-org/llama.cpp) @ `1acee6bf` | MIT | The quantizer that makes the dense GGUF (Q5_K); fetched and built by `scripts/convert.sh` |
| [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) @ `ad1e8991` | MIT | The tensor names, shapes and types and four integer Engram tables that the dense GGUF takes over. No weight of it is used |
| [turboderp, exllamav3](https://github.com/turboderp-org/exllamav3/tree/01194eba7a506a160ec9e05c8e172f2361a0b519) | MIT | The EXL3 format and its codebook. Its reference decoder is the independent check in our tests |
| [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) and [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | The engine. [#1277](https://github.com/1CatAI/1Cat-vLLM/pull/1277) is its DeepSeek-V4.1 base and holds the original of `kernels/v41k/v41k.cu`; [#1335](https://github.com/1CatAI/1CatRT/issues/1335) and [#1792](https://github.com/1CatAI/1Cat-vLLM/pull/1792) describe reusing decoded weights across rows and cooperating thread groups |
| [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) | BSD-3-Clause | The multiply in `shared4k.cu` |
| [Dennis Vertzyas, v100-skinny](https://github.com/dnv2003/v100-skinny) | MIT | The shape of Volta kernels that share one input panel, by way of kit 23 |

The licences are in [LICENSES](LICENSES/) and [engine/LICENSES](engine/LICENSES/); [engine/NOTICE](engine/NOTICE) names every source inside the engine. PLI Labs' own work here: the packer and loader for whole experts on eight cards,
the decode, prompt and shared-expert kernels as modified, the two-stage support for the 1214 settings, and the measurements.
