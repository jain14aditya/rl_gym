from setuptools import find_packages, setup


setup(
	name="workspace-rl-gym",
	version="0.1.0",
	package_dir={"": "src"},
	packages=find_packages("src"),
	install_requires=["gymnasium>=0.29,<1.1", "numpy>=1.22"],
	extras_require={"dev": ["pytest>=7.0"]},
)