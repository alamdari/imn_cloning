# Urban-EPR

## Overview

This repository contains data and models related to the Urban-EPR project. The project includes various data sets for urban mobility and a series of baseline models for simulating human mobility. 

## File Structure

The repository is organized as follows:

- Code Instruction file with step-bystep instructions on how to reproduce eachfinding: `Code Instruction.ipynb` and `Code Instruction.html`

- **data/:** Contains the grid map data and check-in trajectory data.
  - **grid_map/**: Grid map data for different cities.
  - **mobility/**: Check-in trajectory data.
  - **OD_matrix/**: Extracted OD matrices data for various cities.
  - **OD_matrix(NYC)/**: Simluated OD matrices data for New York City via different spatial location choice models.
  - **UO_parameters(NYC)/**: Parameters alpha, beta and their corresponding CPC score for New York City.

- **code/**
  - Contains the code for different baseline models.
    - `CTRW.py`
    - `MPRW.py`
    - `EPR.py`
    - `REPR.py`
    - `MEPR.py`
    - `DEPR.py`
    - `WEPR.py`

  - Code for the Urban-EPR ablation model with  a log-normal distribution for waiting time and a distance-based location choice model.
    - `Ablation_EPR.py`
  - Code for the Urban-EPR model。
    - `Urban_EPR.py`

## Running the Models

Run the script with the suffix `baseline`.

## Privacy Data Notice

Mobile signaling data and corresponding OD matrices for **Wuhan**, **Shenzhen**, and **Shanghai** cannot be provided due to privacy reasons.

