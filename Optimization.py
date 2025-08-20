# -*- coding: utf-8 -*-
"""
DAMASK Simulation and Bayesian Optimization Framework
Created on Thu May 12 14:43:10 2022
@author: dell
"""

import GPy
from typing import Tuple, List, Dict
import scipy
from scipy import stats
import shutil
import random
import pandas as pd
import numpy as np
import os 
import glob
import csv
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_squared_error
from scipy.interpolate import interp1d

# Emukit imports
from emukit.core import ParameterSpace, ContinuousParameter
from emukit.core.initial_designs import RandomDesign
from GPy.models import GPRegression
from emukit.model_wrappers import GPyModelWrapper
from emukit.core.acquisition import IntegratedHyperParameterAcquisition

# Bayesian optimization components
from emukit.bayesian_optimization.loops import BayesianOptimizationLoop
from emukit.bayesian_optimization.acquisitions import ExpectedImprovement
from emukit.core.optimization import GradientAcquisitionOptimizer

# Stopping conditions
from emukit.core.loop import FixedIterationsStoppingCondition

import warnings
warnings.filterwarnings('ignore')


class DamaskSimulator:
    """
    A class to manage DAMASK material simulations and parameter optimization.
    """
    
    def __init__(
        self,
        SolidSolutionStrength_range: Tuple[float, float, float] = (200, 500, 20),
        v0_range: Tuple[float, float, float] = (1, 10, 0.5),
        Qedge_range: Tuple[float, float, float] = (2, 6, 0.2),
        p_slip_range: Tuple[float, float, float] = (0.3, 1, 0.1),
        q_slip_range: Tuple[float, float, float] = (1, 1.5, 0.1),
        b_range: Tuple[float, float, float] = (0.001, 0.1, 0.05),
        CLambdaSlip_range: Tuple[float, float, float] = (5, 20, 1),
        Qsd_range: Tuple[float, float, float] = (3, 6, 0.2),
        Catomicvolume_range: Tuple[float, float, float] = (1, 2, 0.1),
        Cedgedipmindistance_range: Tuple[float, float, float] = (1, 2, 0.1),
        r_twin_range: Tuple[float, float, float] = (3, 10, 1),
        cmfptwin_range: Tuple[float, float, float] = (5, 20, 1),
        s_trans_range: Tuple[float, float, float] = (3, 10, 1),
        cmfptrans_range: Tuple[float, float, float] = (5, 20, 1),
    ):
        """
        Initialize the DAMASK simulator with parameter ranges.
        
        Args:
            Various parameter ranges for material properties
        """
        random.seed(69)
        self.SolidSolutionStrength_range = SolidSolutionStrength_range
        self.v0_range = v0_range
        self.Qedge_range = Qedge_range
        self.p_slip_range = p_slip_range
        self.q_slip_range = q_slip_range
        self.b_range = b_range
        self.CLambdaSlip_range = CLambdaSlip_range
        self.Qsd_range = Qsd_range
        self.Catomicvolume_range = Catomicvolume_range
        self.Cedgedipmindistance_range = Cedgedipmindistance_range
        self.r_twin_range = r_twin_range
        self.cmfptwin_range = cmfptwin_range
        self.s_trans_range = s_trans_range
        self.cmfptrans_range = cmfptrans_range
        
    def run_simulation(self, filename: str, i: int, wait: bool = True) -> int:
        """
        Run the DAMASK simulation and postprocessing.
        
        Args:
            filename: Base filename for output
            i: Simulation index
            wait: Whether to wait for simulation completion
            
        Returns:
            Exit code (0 for success, non-zero for errors)
        """
        if wait:
            cmd = f"sh run.sh Myself.geom Myself_tensionX.spectralOut Myself_tensionX.txt {i}_{filename}_{i}"
        else:
            cmd = f"sh run_no_wait.sh {filename}.geom {filename}.spectralOut {filename}.txt {i}"
        
        return os.system(cmd)
    
    def edit_material_parameters(self, i: int, params: List[float]) -> None:
        """
        Edit the material.config file with new parameter values.
        
        Args:
            i: Parameter set index
            params: List of parameter values
        """
        # Helper functions for formatting parameter lines
        def tau0_slip_edit(num1: float, num2: float) -> str:
            return f'tau0_slip               {num1}e6  {num2}e6 0 60e6 0 60e6\n'        

        def tau0_twin_edit(num1: float, num2: float) -> str:
            return f'tau0_twin              {num1}e6 0 0 {num2}e6\n'

        def n_twin_edit(num: float) -> str:
            return f'n_twin                  {num}\n'      

        # Read the material.config file
        path = 'material.config'
        with open(path) as f:
            lines = f.readlines()
            
        # Update specific parameter lines
        lines[55] = tau0_slip_edit(params[i][0], params[i][1])
        lines[58] = tau0_twin_edit(params[i][2], params[i][3])
        lines[77] = n_twin_edit(params[i][4])

        # Write the updated content back to the file
        with open('material.config', 'w') as f:
            f.writelines(lines)
    
    def run_single_simulation(self, i: int, params: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run a single simulation and return the results.
        
        Args:
            i: Simulation index
            params: Parameter values
            
        Returns:
            Tuple of strain and stress arrays
        """
        self.edit_material_parameters(i, params)
        
        # Create a unique filename based on parameters
        filename = '_'.join(str(float(p)) for p in params[i])
        j = i
        
        # Run the simulation
        error_code = self.run_simulation(filename, j, wait=True)
        print(f"Simulation exit code: {error_code}")
        
        # Create output directory and copy results
        output_dir = f'workbench/{j}_{filename}_{j}'
        os.makedirs(output_dir, exist_ok=True)
        shutil.copy2('postProc/Myself_tensionX.txt', f'{output_dir}/{filename}.txt')
        shutil.copy2('material.config', f'{output_dir}/material.config')
        
        # Process and return the results
        values = self.preprocess_results(f'{output_dir}/{filename}.txt', to_csv=False)
        print(f'Completed Simulation #{i}')
        
        return values
    
    def preprocess_results(self, path: str, to_csv: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess simulation results from a text file.
        
        Args:
            path: Path to the results file
            to_csv: Whether to save as CSV
            
        Returns:
            Tuple of strain and stress arrays
        """
        df = pd.read_csv(path, skiprows=5, delimiter="\t")
        strain = df["Mises(ln(V))"]
        stress = df["Mises(Cauchy)"]
        
        if to_csv:
            name_list = path.split('/')
            data = {
                "Trimmed Stress": stress,
                "Trimmed Strain": strain
            }
            newdf = pd.DataFrame(data)
            newdf.to_csv(name_list[-1] + ".csv", index=False)
        
        return np.array(strain), np.array(stress)
    
    def get_hardening_rate(self, strain: np.ndarray, stress: np.ndarray, i: int) -> float:
        """Calculate the hardening rate at a specific point."""
        return (stress[i+1] - stress[i]) / (strain[i+1] - strain[i])
    
    def load_experimental_data(self, path: str) -> np.ndarray:
        """
        Load and preprocess experimental data.
        
        Args:
            path: Path to experimental data file
            
        Returns:
            Interpolated experimental stress values
        """
        df = pd.read_csv(path)
        exp_stress = np.array(df['2'].fillna(0))  # No multiplication by 1e6
        exp_strain = np.array(df['1'].fillna(0))
        
        # Get simulation strain range
        sim_strain = np.array(df['6'].fillna(0))
        x_min, x_max = 0, exp_strain.max()
        prune = np.logical_and(sim_strain >= x_min, sim_strain < x_max)
        sim_strain = sim_strain[prune]
        
        # Interpolate to simulation strain points
        f = interp1d(exp_strain, exp_stress, bounds_error=False, fill_value="extrapolate")
        return f(sim_strain)
    
    def D1_loss(self, exp_stress: np.ndarray, sim_stress: np.ndarray) -> float:
        """Calculate D1 loss (normalized RMSE)."""
        return np.sqrt(np.sum(np.square(sim_stress - exp_stress)) / np.sum(np.square(exp_stress))
    
    def hardening_rate_loss(self, exp_stress: np.ndarray, sim_strain: np.ndarray, sim_stress: np.ndarray) -> float:
        """Calculate hardening rate loss."""
        hr_sim, hr_exp = [], []
        for i in range(len(sim_strain)-1):
            hr_sim.append(self.get_hardening_rate(sim_strain, sim_stress, i))
            hr_exp.append(self.get_hardening_rate(sim_strain, exp_stress, i))
        
        hr_sim, hr_exp = np.array(hr_sim), np.array(hr_exp)
        return np.sqrt(np.sum(np.square(hr_sim - hr_exp)) / np.sum(np.square(hr_exp)))
    
    def combined_loss(self, exp_stress: np.ndarray, sim_strain: np.ndarray, 
                     sim_stress: np.ndarray, w1: float = 0.5, w2: float = 0.5) -> float:
        """Calculate combined loss from D1 and hardening rate losses."""
        d1 = self.D1_loss(exp_stress, sim_stress)
        d_hr = self.hardening_rate_loss(exp_stress, sim_strain, sim_stress)
        return w1 * d1 + w2 * d_hr


def objective_function(parameter_space: np.ndarray) -> np.ndarray:
    """
    Objective function for Bayesian optimization.
    
    Args:
        parameter_space: Array of parameter values
        
    Returns:
        Array of loss values
    """
    simulator = DamaskSimulator()
    exp_stress = simulator.load_experimental_data('exp.csv')
    
    losses = []
    for i in range(len(parameter_space)):
        try:
            strain, stress = simulator.run_single_simulation(i, parameter_space)
            # Ensure consistent length
            min_len = min(len(exp_stress), len(stress))
            loss = simulator.combined_loss(
                exp_stress[:min_len], 
                strain[:min_len], 
                stress[:min_len],
                0.5, 0.5
            )
            losses.append(loss)
        except Exception as e:
            print(f"Simulation {i} failed: {str(e)}")
            losses.append(np.nan)  # Use NaN for failed simulations
    
    return np.array(losses).reshape(-1, 1)


def get_standard_normal_pdf_cdf(
    x: np.array, mean: np.array, standard_deviation: np.array
) -> Tuple[np.array, np.array, np.array]:
    """
    Calculate PDF and CDF of standard normal distribution.
    
    Args:
        x: Non-standardized input
        mean: Mean for normalization
        standard_deviation: Standard deviation for normalization
        
    Returns:
        Tuple of (normalized x, PDF, CDF)
    """
    u = (x - mean) / standard_deviation
    pdf = scipy.stats.norm.pdf(u)
    cdf = scipy.stats.norm.cdf(u)
    return u, pdf, cdf


def calculate_metrics(loop, loop_state) -> None:
    """
    Calculate optimization metrics at each iteration.
    
    Args:
        loop: Bayesian optimization loop
        loop_state: Current state of the optimization loop
    """
    # Generate parameter grid for evaluation
    ax = []
    for i in range(5, 30):
        for j in range(30, 60):
            for k in range(35, 70):
                for l in range(60, 120):
                    for p in range(3, 8):
                        ax.append([i, j, k, l, p])
    ax = np.array(ax)
    
    # Predict mean and variance for all points
    mean, var = loop.model_updaters[0].model.predict(ax)
    standard_deviation = np.sqrt(var)
    
    # Calculate improvement metrics
    y_minimum = np.min(loop.model_updaters[0].model.Y, axis=0)
    u, pdf, cdf = get_standard_normal_pdf_cdf(y_minimum, mean, standard_deviation)
    improvement = standard_deviation * (u * cdf + pdf)
    
    # Store metrics
    if not hasattr(loop, 'metrics'):
        loop.metrics = {
            'improvement': [],
            'min_mean': [],
            'min_loc': []
        }
    
    loop.metrics['improvement'].append(improvement)
    loop.metrics['min_mean'].append(np.min(mean))
    loop.metrics['min_loc'].append(ax[np.argmin(mean)])


def run_bayesian_optimization() -> None:
    """Main function to run Bayesian optimization for DAMASK parameter tuning."""
    # Define parameter space
    parameter_space = ParameterSpace([
        ContinuousParameter('tau0_slip1', 5, 30), 
        ContinuousParameter('tau0_slip2', 30, 60),
        ContinuousParameter('tau0_twin1', 35, 70),
        ContinuousParameter('tau0_twin2', 60, 120),
        ContinuousParameter('n_twin', 3, 8)
    ])
    
    # Generate initial design
    num_data_points = 20
    design = RandomDesign(parameter_space)
    X = design.get_samples(num_data_points)
    
    # Evaluate initial points
    Y = objective_function(X)
    
    # Set up Gaussian Process model
    model_gpy = GPRegression(X, Y)
    model_gpy.kern.set_prior(GPy.priors.Uniform(0, 5))
    model_gpy.likelihood.variance.constrain_fixed(0.001)
    model_emukit = GPyModelWrapper(model_gpy)
    
    # Set up acquisition function
    acquisition_generator = lambda model: ExpectedImprovement(model, jitter=0)
    expected_improvement_integrated = IntegratedHyperParameterAcquisition(
        model_emukit, acquisition_generator
    )
    
    # Set up optimizer
    optimizer = GradientAcquisitionOptimizer(space=parameter_space)
    
    # Create Bayesian optimization loop
    bayesopt_loop = BayesianOptimizationLoop(
        model=model_emukit,
        space=parameter_space,
        acquisition=expected_improvement_integrated,
        batch_size=1
    )
    
    # Add metrics calculation to iteration end event
    bayesopt_loop.iteration_end_event.append(calculate_metrics)
    
    # Run optimization
    stopping_condition = FixedIterationsStoppingCondition(i_max=100)
    bayesopt_loop.run_loop(objective_function, stopping_condition)
    
    # Save results
    save_optimization_results(bayesopt_loop)


def save_optimization_results(bayesopt_loop) -> None:
    """
    Save optimization results to CSV files.
    
    Args:
        bayesopt_loop: Bayesian optimization loop with results
    """
    # Save parameter and objective values
    pd.DataFrame(bayesopt_loop.loop_state.X).to_csv('parameters.csv')
    pd.DataFrame(bayesopt_loop.loop_state.Y).to_csv('objectives.csv')
    
    # Save best objective values over iterations
    objective_progress = np.minimum.accumulate(bayesopt_loop.loop_state.Y)
    pd.DataFrame(objective_progress).to_csv('iteration_progress.csv')
    
    # Save parameter distributions
    xmin = bayesopt_loop.loop_state.X.min()
    xmax = bayesopt_loop.loop_state.X.max()
    xs = np.linspace(xmin, xmax, 100)
    pd.DataFrame(xs).to_csv('parameter_range.csv')
    
    # Save kernel density estimates for each parameter
    for i, param_name in enumerate(bayesopt_loop.space.parameter_names):
        kernel = stats.gaussian_kde(bayesopt_loop.loop_state.X[:, i])
        pd.DataFrame(kernel(xs)).to_csv(f'kde_{param_name}.csv')
    
    # Save improvement metrics at selected iterations
    iteration_indices = [0, 3, 6, 9, 12, 15, 19, 22, 25, 29, 32, 35, 39, 59, 89]
    for idx in iteration_indices:
        if idx < len(bayesopt_loop.metrics['improvement']):
            pd.DataFrame(bayesopt_loop.metrics['improvement'][idx]).to_csv(f'improvement_{idx}.csv')


if __name__ == '__main__':
    run_bayesian_optimization()