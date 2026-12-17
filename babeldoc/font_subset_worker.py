"""Spawn target kept independent of the translation engine on Windows."""


def subset_fonts(pdf_path, output_path):
    import pymupdf

    # Exceptions give multiprocessing a non-zero exit code. The parent owns
    # the timeout, output validation and fallback to the original document.
    with pymupdf.open(pdf_path) as pdf:
        pdf.subset_fonts(fallback=False)
        pdf.save(output_path)
