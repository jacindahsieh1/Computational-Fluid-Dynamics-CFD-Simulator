Computational Fluid Dynamics (CFD) Simulator
============================================

Program Description
--------------------
This program was coded for a first-year university course project, hence the use of an external tutorial and claude.ai chats (linked at the bottom of this file). However, there are still plans to continue updating this program after the submission of the project.

The program implements the Navier-Stokes and pressure Poisson equations to model airflow. As of 10 Dec. 2026, only a cube and a sphere can be added into the simulator (displayed as a square and a circle in 2D), and the airflow is modeled using a static 2D vector field in a 2x2 grid. Future goals include upgrading the model from a static 2D vector field to animated airflow and including more objects.

User Guide
-----------
Files needed to run the program:
- flow_around_obstacles.py
- init.py
- layer_builder.py
- main.py

In the main file (main.py), run the program and follow the output directions in the terminal. You will be prompted to enter a shape, then its size and location (if applicable). The program will take a bit of time before displaying the outputs.

Relevant Links
--------------
coding process: [documentation](https://docs.google.com/document/d/1W1JeR6b1kEkTl3R43A3dR9jcDNqIuvganvVVKDu76h4/edit?usp=sharing)

referenced tutorial: [CFD Python: 12 steps to Navier-Stokes by Lorena Barba](https://lorenabarba.com/blog/cfd-python-12-steps-to-navier-stokes/)

claude.ai chats:

[outline](https://claude.ai/share/f616d692-d934-462b-a3a3-dc7e2b1f3f4d)

[outline clarification](https://claude.ai/share/57820da3-561d-49cd-9fe3-a6c22a4c6965)

[debugging](https://claude.ai/share/ee0b6b9f-a4ae-4dcc-8188-9d79fa23a6ae)
