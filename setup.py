from setuptools import setup, find_packages

setup(
    name="mosaic_generator",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "pillow>=10.0.0",
        "gradio>=4.0.0",
    ],
    python_requires=">=3.8",
)