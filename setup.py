from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="emns",
    version="2.0.0",
    author="Cahit Karahan",
    description="Evolvable Modular Neural Systems, revisited: a faithful EMNS learner with experiments",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/theomgdev/EMNS",
    packages=find_packages(include=["emns", "emns.*"]),
    install_requires=["numpy>=1.21"],
    extras_require={"experiments": ["matplotlib>=3.5", "scipy>=1.7"], "test": ["pytest>=7"]},
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="evolution strategies, self-adaptation, gradient-free learning, continual learning",
)
