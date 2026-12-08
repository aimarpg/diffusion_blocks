# Benchmark de generación

Juez y características MAUVE: openai-community/gpt2-large@32b71b12. 500 prompts de test, 16 tokens de prompt, 128 nuevos. Referencia: human_reference. Gen PPL baja es mejor solo si la diversidad se mantiene cerca de la humana.

![frontera](frontier.png)

![progreso](progress.png)

| Sistema | Gen PPL (IC95) | MAUVE | Entropía | distinct-3 | rep-4 | dup. seeds | long. | EOS |
|---|---|---|---|---|---|---|---|---|
| human_reference | 7.5 (7.4–7.7) | — | 4.01 | 0.673 | 0.014 | — | 126 | 0.09 |
| baseline_ar_ep0.333_greedy | 4.4 (4.3–4.5) | 0.91 | 3.75 | 0.314 | 0.091 | — | 126 | 0.15 |
| baseline_ar_ep0.333_t0.7 | 6.6 (6.4–6.7) | 0.96 | 3.89 | 0.518 | 0.028 | 0.00 | 126 | 0.13 |
| baseline_ar_ep0.333_t0.85 | 9.5 (9.2–9.8) | 0.96 | 3.97 | 0.594 | 0.020 | 0.00 | 127 | 0.07 |
| baseline_ar_ep0.333_t1 | 24.0 (22.8–25.4) | 0.88 | 4.07 | 0.700 | 0.011 | 0.00 | 127 | 0.08 |
| baseline_ar_ep0.667_greedy | 4.4 (4.3–4.4) | 0.79 | 3.82 | 0.327 | 0.062 | — | 126 | 0.11 |
| baseline_ar_ep0.667_t0.7 | 6.0 (5.9–6.2) | 0.94 | 3.91 | 0.520 | 0.030 | 0.00 | 126 | 0.10 |
| baseline_ar_ep0.667_t0.85 | 8.4 (8.2–8.7) | 0.97 | 3.96 | 0.597 | 0.020 | 0.00 | 126 | 0.10 |
| baseline_ar_ep0.667_t1 | 19.5 (18.5–20.7) | 0.94 | 4.06 | 0.697 | 0.011 | 0.00 | 126 | 0.09 |
| baseline_ar_ep1_greedy | 4.4 (4.3–4.4) | 0.92 | 3.82 | 0.340 | 0.062 | — | 126 | 0.13 |
| baseline_ar_ep1_t0.7 | 6.0 (5.8–6.1) | 0.95 | 3.91 | 0.532 | 0.029 | 0.00 | 126 | 0.12 |
| baseline_ar_ep1_t0.85 | 8.4 (8.1–8.6) | 0.96 | 3.96 | 0.598 | 0.021 | 0.00 | 126 | 0.11 |
| baseline_ar_ep1_t1 | 19.4 (18.3–20.5) | 0.95 | 4.05 | 0.702 | 0.011 | 0.00 | 126 | 0.11 |
| diffusion_seq_full_ep0.333 | 6.2 (6.1–6.3) | 0.92 | 3.83 | 0.433 | 0.040 | 0.00 | 125 | 0.13 |
| diffusion_seq_full_ep0.667 | 5.6 (5.5–5.7) | 0.93 | 3.85 | 0.442 | 0.042 | 0.00 | 126 | 0.10 |
| diffusion_seq_full_ep1 | 5.4 (5.3–5.5) | 0.94 | 3.86 | 0.451 | 0.037 | 0.00 | 126 | 0.10 |
| diffusion_seq_split_ep0.111 | 7.3 (7.2–7.5) | 0.93 | 3.81 | 0.442 | 0.046 | 0.00 | 126 | 0.14 |
| diffusion_seq_split_ep0.222 | 6.2 (6.0–6.3) | 0.96 | 3.85 | 0.447 | 0.043 | 0.00 | 126 | 0.12 |
| diffusion_seq_split_ep0.333 | 5.8 (5.7–5.9) | 0.95 | 3.86 | 0.448 | 0.038 | 0.00 | 126 | 0.11 |

## Comparaciones pareadas de Gen PPL

| A | B | Gen PPL A/B (IC95) | P(A menor) |
|---|---|---|---|
| diffusion_seq_full_ep0.333 | baseline_ar_ep0.333_greedy | 1.404 (1.377–1.435) | 0.000 |
| diffusion_seq_full_ep0.333 | baseline_ar_ep0.333_t0.7 | 0.944 (0.923–0.965) | 1.000 |
| diffusion_seq_full_ep0.333 | baseline_ar_ep0.333_t0.85 | 0.653 (0.633–0.672) | 1.000 |
| diffusion_seq_full_ep0.333 | baseline_ar_ep0.333_t1 | 0.258 (0.244–0.272) | 1.000 |
| diffusion_seq_full_ep0.667 | baseline_ar_ep0.667_greedy | 1.278 (1.254–1.302) | 0.000 |
| diffusion_seq_full_ep0.667 | baseline_ar_ep0.667_t0.7 | 0.925 (0.904–0.947) | 1.000 |
| diffusion_seq_full_ep0.667 | baseline_ar_ep0.667_t0.85 | 0.665 (0.645–0.686) | 1.000 |
| diffusion_seq_full_ep0.667 | baseline_ar_ep0.667_t1 | 0.287 (0.271–0.302) | 1.000 |
| diffusion_seq_full_ep1 | baseline_ar_ep1_greedy | 1.245 (1.221–1.267) | 0.000 |
| diffusion_seq_full_ep1 | baseline_ar_ep1_t0.7 | 0.909 (0.889–0.930) | 1.000 |
| diffusion_seq_full_ep1 | baseline_ar_ep1_t0.85 | 0.648 (0.628–0.669) | 1.000 |
| diffusion_seq_full_ep1 | baseline_ar_ep1_t1 | 0.280 (0.264–0.296) | 1.000 |
| diffusion_seq_split_ep0.333 | baseline_ar_ep0.333_greedy | 1.315 (1.289–1.341) | 0.000 |
| diffusion_seq_split_ep0.333 | baseline_ar_ep0.333_t0.7 | 0.884 (0.865–0.904) | 1.000 |
| diffusion_seq_split_ep0.333 | baseline_ar_ep0.333_t0.85 | 0.611 (0.593–0.629) | 1.000 |
| diffusion_seq_split_ep0.333 | baseline_ar_ep0.333_t1 | 0.241 (0.228–0.255) | 1.000 |
| diffusion_seq_split_ep0.333 | diffusion_seq_full_ep0.333 | 0.937 (0.917–0.955) | 1.000 |
