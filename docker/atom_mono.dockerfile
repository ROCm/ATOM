# Adds the atom-mono wheel to an ATOM image and enables it.
# The build fails when the wheel does not match the ATOM in the image.
ARG BASE
FROM ${BASE}
COPY atom_mono-*.whl check_atom_mono.py config.json /tmp/atom_mono/
RUN python3 -m pip install --no-cache-dir --no-index --no-deps /tmp/atom_mono/*.whl && \
    ATOM_EXTENSIONS=atom_mono python3 /tmp/atom_mono/check_atom_mono.py /tmp/atom_mono && \
    rm -rf /tmp/atom_mono
ENV ATOM_EXTENSIONS=atom_mono
