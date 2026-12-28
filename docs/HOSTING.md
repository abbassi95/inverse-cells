# Online version of the demo

Nothing has been deployed. This page collects what an online version would need. The rules of Hugging Face Spaces were read on 2026-12-28 and can change
([overview](https://huggingface.co/docs/hub/spaces-overview), [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu), [hardware](https://huggingface.co/docs/hub/spaces-gpus)).

## What the demo needs

Measured with the installed package on two CPU threads of a laptop (PyTorch 2.15.0): 471 MB of memory after a design, 9 to 11 s for 12 designs with 9 solver calls, 11 to 19 s with 17 calls.
The server handles one design at a time. It is ready for a few visitors, not for many at once.

## Options

| option | cost | work | speed for a visitor |
|---|---|---|---|
| Docker Space on CPU Basic (2 vCPU, 16 GB) | no hourly cost, but creating it needs a paid plan (PRO) | small, the present page and server run unchanged | about 10 s per request, visitors wait for each other, start-up after 48 h without visitors |
| Gradio Space on ZeroGPU | free for up to two Spaces per account in good standing, daily GPU quota per visitor | medium, the page has to be connected to Gradio functions | about 1 s of GPU time per request, plus waiting time |
| Static Space with stored designs | free | medium, a set of requests is computed in advance | immediate, but no free choice of properties |
| Static Space with the solver in the browser | free | large, solver and networks have to be ported to JavaScript or ONNX | not known |

An online version is feasible. The Docker Space is the recommended first step if a paid plan is acceptable, because the page stays the same. Otherwise a static Space with stored
designs is the simplest free option.

## Docker Space

This file has not been tested. The server accepts outside connections only with `--host 0.0.0.0`.

```dockerfile
FROM python:3.13-slim
RUN pip install --no-cache-dir "torch>=2.1,!=2.16.0" --index-url https://download.pytorch.org/whl/cpu
COPY . /app
RUN pip install --no-cache-dir /app
EXPOSE 7860
CMD ["inverse-cells", "demo", "--host", "0.0.0.0", "--port", "7860"]
```

The README of the Space needs `sdk: docker` and `app_port: 7860` in its header.

## Before an online version

- A public Space shows the code and the trained generators, so the repository should be public first.
- Limit the effort per visitor. The server already limits a request to 65 solver calls, 12 candidates and 100 kB, but not the number of requests.
- Test on the target hardware with several visitors at the same time.
