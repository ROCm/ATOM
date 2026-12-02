# Documentation Development

This site and the [Lumen site](https://rocm.github.io/ATOM/lumen/) are Sphinx projects written in MyST Markdown with the Furo theme:

| Site | Source | Published at |
|---|---|---|
| AtomRL | `atomrl/atomrl-docs/docs/source` | <https://rocm.github.io/ATOM/atomrl/> |
| Lumen | `atomrl/lumen/lumen-docs/docs/source` | <https://rocm.github.io/ATOM/lumen/> |

## Build locally

From the ATOM repository root:

```bash
python -m pip install -r atomrl/atomrl-docs/docs/requirements.txt \
                      -r atomrl/lumen/lumen-docs/docs/requirements.txt
sphinx-build -W --keep-going -b html atomrl/atomrl-docs/docs/source /tmp/atomrl-docs
sphinx-build -W --keep-going -b html atomrl/lumen/lumen-docs/docs/source /tmp/lumen-docs
python -m http.server 8000 --directory /tmp     # open http://localhost:8000/atomrl-docs/
```

`-W` turns warnings into errors, as in CI: every page must be in a toctree and every `{doc}` link must resolve.

## Publishing

The [Deploy AtomRL Documentation](https://github.com/ROCm/ATOM/actions/workflows/deploy-atomrl-docs.yml) workflow builds both sites with the commands above and copies them to the `atomrl/` and `lumen/` folders of the `gh-pages` branch. It runs on every push to `main` that touches either docs tree, and can be started by hand (`workflow_dispatch`).

## Writing conventions

- One topic per page; put new pages in the toctree of the section they belong to in `index.md`.
- Link work that is not merged only from {doc}`/roadmap`, with the pull request and its status.
- Quote measured numbers with their hardware, image and run length, and link the example that reproduces them.
