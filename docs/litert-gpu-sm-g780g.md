# LiteRT GPU delegation report: SM-G780G

## Runtime observation

- Device: Galaxy SM-G780G, Android 13.
- LiteRT Android AAR: 2.4.2. `TfLiteVersion()` reports 2.23.0.
- OpenCL is unavailable on this device; LiteRT uses OpenGL.
- GPU delegation: 134/6184 nodes, across 3 GPU partitions. LiteRT's metrics API counts operations across active subgraphs. The FlatBuffer has 6184 nodes in `main` and 10 empty helper subgraphs.
- GPU error reporting names `ADD` with rank-6 input tensors as unsupported (`bad input dims size: 6`). LiteRT's buffered error string itself ends partway through a later tensor name, after three complete names, so it still does not expose every rejected node name.

## FlatBuffer operator inventory

The model is 48,667,808 bytes and has 24 operator-code entries. The graph contains no custom DFT opcode and no `GATHER_ND`; DFT work was lowered to builtin operations.

| Operator | Version | Nodes |
|---|---:|---:|
| RESHAPE | 1 | 1433 |
| MUL | 1 | 728 |
| BATCH_MATMUL | 1 | 724 |
| TRANSPOSE | 6 | 595 |
| ADD | 1 | 529 |
| CONV_2D | 1 | 463 |
| SUB | 1 | 316 |
| SLICE | 1 | 290 |
| MEAN | 1 | 243 |
| DEPTHWISE_CONV_2D | 1 | 177 |
| SQRT | 1 | 116 |
| DIV | 1 | 116 |
| FULLY_CONNECTED | 5 | 114 |
| L2_NORMALIZATION | 1 | 96 |
| SOFTMAX | 1 | 58 |
| GELU | 1 | 40 |
| LOGISTIC | 1 | 40 |
| BROADCAST_TO | 2 | 33 |
| CONCATENATION | 1 | 23 |
| TOPK_V2 | 1 | 10 |
| LESS | 1 | 10 |
| SELECT | 1 | 10 |
| STABLEHLO_SCATTER | 1 | 10 |
| SUM | 1 | 10 |
| **Total** |  | **6184** |

## Confirmed rank-6 ADD nodes

FlatBuffer inspection finds 40 `ADD` nodes whose inputs and output are rank 6 Float32 tensors. These are in the `FFTAttention` path. The table counts nodes by tensor shape.

| Count | Shape | Type |
|---:|---|---|
| 4 | `[1,16,16,16,4,4]` | Float32 |
| 4 | `[1,32,8,8,8,8]` | Float32 |
| 4 | `[1,64,4,4,16,16]` | Float32 |
| 4 | `[1,128,2,2,32,32]` | Float32 |
| 4 | `[1,8,32,32,4,4]` | Float32 |
| 4 | `[1,16,16,16,8,8]` | Float32 |
| 4 | `[1,32,8,8,16,16]` | Float32 |
| 4 | `[1,64,4,4,32,32]` | Float32 |
| 2 | `[1,4,64,64,4,4]` | Float32 |
| 2 | `[1,8,32,32,8,8]` | Float32 |
| 2 | `[1,16,16,16,16,16]` | Float32 |
| 2 | `[1,32,8,8,32,32]` | Float32 |

Other operations also reference rank-greater-than-4 tensors: RESHAPE 733 nodes, MUL 290, TRANSPOSE 120, SUB 80, FULLY_CONNECTED 80, BROADCAST_TO 33, and SUM 10. These are graph candidates to check against the complete delegate diagnostics; their rank alone does not prove GPU rejection.

## Current decision

The current configuration is hybrid GPU + CPU. The confirmed rank-6 ADD failure sits inside a larger high-rank FFTAttention graph, so changing only those 40 nodes is not yet justified. Keep the original model unchanged until complete delegate rejection details are captured and CPU/GPU output parity is measured.
