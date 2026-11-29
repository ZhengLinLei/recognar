from glob import glob

from setuptools import find_packages, setup

PACKAGE = "recognar_ros"

setup(
    name=PACKAGE,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        (f"share/{PACKAGE}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Recognar maintainers",
    maintainer_email="maintainer@example.com",
    description="ROS 2 node running Recognar persistent identities.",
    license="Proprietary",
    entry_points={"console_scripts": [f"recognar_node = {PACKAGE}.recognar_node:main"]},
)
