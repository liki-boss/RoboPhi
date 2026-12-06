# Model results (chance = 50% for every task type)

| Model | Views | Tasks run | Overall | depth | grip |
|---|---|---|---|---|---|
| gemini-3-flash-preview | L | 14/48 | 75% (9/12; 47–91), 2 crashed | 75% (9/12; 47–91), 2 crashed | – |
| gemini-3-flash-preview | LR | 10/48 | 100% (10/10; 72–100) | 100% (10/10; 72–100) | – |
| gemini-robotics-er-2-preview | L | 22/48 | 95% (20/21; 77–99), 1 crashed | 95% (19/20; 76–99) | 100% (1/1; 21–100), 1 crashed |

## Depth: does the model pick the lower hand?

| Model | Views | Lower hand is closer | Lower hand is further | Answered the lower hand |
|---|---|---|---|---|
| gemini-3-flash-preview | L | 100% (7/7; 65–100) | 40% (2/5; 12–77) | 10/12 |
| gemini-3-flash-preview | LR | 100% (6/6; 61–100) | 100% (4/4; 51–100) | 6/10 |
| gemini-robotics-er-2-preview | L | 100% (10/10; 72–100) | 90% (9/10; 60–98) | 11/20 |

## Grip: by how much the two grips differ

| Model | Views | 25–40 mm | 40+ mm |
|---|---|---|---|
| gemini-robotics-er-2-preview | L | 100% (1/1; 21–100) | – |

## One lens vs both (same moments)

| Model | Tasks | Right, one lens | Right, both lenses | Right only with one | Right only with both |
|---|---|---|---|---|---|
| gemini-3-flash-preview | 10 | 8 | 10 | 0 | 2 |

Accuracy is over scored trials; the bracket is the 95% Wilson interval. Crashed trials (API errors) are listed, never counted as right.
