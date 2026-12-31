from setuptools import setup, find_packages

with open("neurovqe2/requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="neurovqe2",
    version="2.0.0",
    author="Sarfaraj",
    author_email="sarfaraj@example.com",
    description="Leakage-controlled, cost-aware neural architecture search for VQE",
    long_description=open("README.md").read() if Path("README.md").exists() else "",
    long_description_content_type="text/markdown",
    url="https://github.com/sarfaraj8927/NuroVQE",
    packages=find_packages(include=["neurovqe2", "neurovqe2.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest", "black", "flake8", "mypy"],
        "docs": ["sphinx", "sphinx-rtd-theme", "myst-parser"],
    },
    entry_points={
        "console_scripts": [
            "neurovqe2=neurovqe2.experiment:main",
            "neurovqe2-scaled=neurovqe2.scaled_runner:main",
            "neurovqe2-orchestrator=neurovqe2.orchestrator:main",
        ],
    },
    include_package_data=True,
    package_data={
        "neurovqe2": ["data/*.json"],
    },
)