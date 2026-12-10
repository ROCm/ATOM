# Documentation Development

This site is a Sphinx project written in MyST Markdown with the Furo theme. Its source is `atomrl/atomrl-docs/docs/source`, published at <https://rocm.github.io/ATOM/atomrl/>.

## Build locally

From the ATOM repository root:

```bash
python -m pip install -r atomrl/atomrl-docs/docs/requirements.txt
sphinx-build -W --keep-going -b html atomrl/atomrl-docs/docs/source /tmp/atomrl-docs
python -m http.server 8000 --directory /tmp/atomrl-docs     # open http://localhost:8000/
```

`-W` turns warnings into errors, as in CI: every page must be in a toctree and every `{doc}` link must resolve.

## Publishing

The [Deploy AtomRL Documentation](https://github.com/ROCm/ATOM/actions/workflows/deploy-atomrl-docs.yml) workflow builds the site with the commands above and copies it to the `atomrl/` folder of the `gh-pages` branch. The old Lumen site URLs under `lumen/` redirect to the AtomRL site; its example pages redirect to {doc}`/examples/sft/index`. The workflow runs on every push to `main` that touches the docs tree, and can be started by hand (`workflow_dispatch`).

## Writing conventions

- One topic per page; put new pages in the toctree of their section in `index.md` (Lumen recipes go in `examples/sft/index.md`).
- Link work that is not merged only from {doc}`/roadmap`, with the pull request and its status.
- Quote measured numbers with their hardware, image and run length, and link the example that reproduces them.
