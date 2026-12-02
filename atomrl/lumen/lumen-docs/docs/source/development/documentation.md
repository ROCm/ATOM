# Documentation Development

This site and the [AtomRL site](https://rocm.github.io/ATOM/atomrl/) are Sphinx projects written in MyST Markdown with the Furo theme. Lumen's source is `atomrl/lumen/lumen-docs/docs/source`, published at <https://rocm.github.io/ATOM/lumen/>.

## Build locally

From the ATOM repository root:

```bash
python -m pip install -r atomrl/lumen/lumen-docs/docs/requirements.txt
sphinx-build -W --keep-going -b html atomrl/lumen/lumen-docs/docs/source /tmp/lumen-docs
python -m http.server 8000 --directory /tmp/lumen-docs
```

`-W` turns warnings into errors, as in CI: every page must be in a toctree and every `{doc}` link must resolve.

## Publishing

The [Deploy AtomRL Documentation](https://github.com/ROCm/ATOM/actions/workflows/deploy-atomrl-docs.yml) workflow builds both sites and copies them to the `atomrl/` and `lumen/` folders of the `gh-pages` branch. It runs on every push to `main` that touches either docs tree, and can be started by hand (`workflow_dispatch`).

## Writing conventions

- One topic per page; put new pages in the toctree of the section they belong to in `index.md`.
- Link work that is not merged only from {doc}`/roadmap`, with the pull request and its status.
- Quote measured numbers with their hardware, batch, sequence length and step range, and link the example that reproduces them.
