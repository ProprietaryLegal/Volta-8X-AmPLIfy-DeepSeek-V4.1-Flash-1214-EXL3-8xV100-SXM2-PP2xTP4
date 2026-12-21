# Credits

If we have missed or misdescribed anyone's work, open an issue and we will correct it.

| Source | Licence | What this build takes from it |
|---|---|---|
| [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT | The model, the DSpark drafter and the Engram design |
| [Avifenesh](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) and [drinkme](https://github.com/avifenesh/drinkme/tree/81b99921c5c4a6fc129dd4104ff96f83fa7b2c50/recipes/deepseek-1214-spark) | MIT (weights), Apache-2.0 (recipe) | The EXL3 routed experts and their layout. The packer reads that format |
| [Rivet Philbot, philbert440/deepseek-v4.1-v100](https://github.com/philbert440/deepseek-v4.1-v100/blob/62af69d4247c154f0e2e970c861717e04a28bbd6/csrc/sm70_turbomind/ops/exl3_moe_sm70.cu) | Apache-2.0 | The Volta EXL3 implementation that all four EXL3 kernels here derive from |
| [turboderp, exllamav3](https://github.com/turboderp-org/exllamav3/tree/01194eba7a506a160ec9e05c8e172f2361a0b519) | MIT | The EXL3 format and its codebook. Its reference decoder is the independent check in our tests |
| [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) and [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | The engine. [#1277](https://github.com/1CatAI/1Cat-vLLM/pull/1277) is its DeepSeek-V4.1 base; [#1335](https://github.com/1CatAI/1CatRT/issues/1335) and [#1792](https://github.com/1CatAI/1Cat-vLLM/pull/1792) describe reusing decoded weights across rows and cooperating thread groups |
| [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) | BSD-3-Clause | The multiply in `shared4k.cu` |
| [Dennis Vertzyas, v100-skinny](https://github.com/dnv2003/v100-skinny) | MIT | The shape of Volta kernels that share one input panel, by way of kit 23 |

The licences are in [LICENSES](LICENSES/). PLI Labs' own work here: the packer and loader for whole experts on eight cards,
the decode, prompt and shared-expert kernels as modified, the two-stage support for the 1214 settings, and the measurements.
