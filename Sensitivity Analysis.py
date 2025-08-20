"""
DAMASK Simulation Parameter Sensitivity Analysis Script
Using Sobol method for global sensitivity analysis
Created on Thu May 12 14:43:10 2022
@author: dell
"""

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


from SALib.analyze import sobol
from SALib.sample import saltelli

import warnings
warnings.filterwarnings('ignore')

class DamaskSimulator:
    """
    DAMASK simulator class for managing material parameters, running simulations, and calculating loss functions
    """
    def init(
        self,
        SolidSolutionStrength_range=(200, 500, 20),
        v0_range=(1, 10, 0.5),
        Qedge_range=(2, 6, 0.2),
        p_slip_range=(0.3, 1, 0.1),
        q_slip_range=(1, 1.5, 0.1),
        b_range=(0.001, 0.1, 0.05),
        CLambdaSlip_range=(5, 20, 1),
        Qsd_range=(3, 6, 0.2),
        Catomicvolume_range=(1, 2, 0.1),
        Cedgedipmindistance_range=(1, 2, 0.1),
        r_twin_range=(3, 10, 1),
        cmfptwin_range=(5, 20, 1),
        s_trans_range=(3, 10, 1),
        cmfptrans_range=(5, 20, 1),
        ):
        """Initialize DAMASK simulator parameter ranges"""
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
        
    def run_simulation(self, filename, i, wait=True):
        """
        Run DAMASK simulation and postprocessing script
        
        Parameters:
            filename: Filename prefix
            i: Simulation index
            wait: Whether to wait for simulation completion
            
        Returns:
            code: Exit status code (0=success, 1=error)
        """
        if wait:
            code = os.system(f"sh run.sh Myself.geom Myself_tensionX.spectralOut Myself_tensionX.txt {filename}_{i}")
        else:
            code = os.system(f"sh run_no_wait.sh {filename}.geom {filename}.spectralOut {filename}.txt {i}")
        return code
    
    def edit_material_parameters(self, i, params):
        """
        Edit material parameters in material.config file
        
        Parameters:
            i: Parameter set index
            params: Array of parameter values
        """
        def SolidSolutionStrength_edit(num):
            return f'SolidSolutionStrength               {num}e6\n'        
        
        def rhoedge0_edit(num):
            return f'rhoedge0                {num}e10  {0}\n' 

        def n_slip_edit(num):
            return f'n_slip                  {num}    {num}\n'  

        def CLambdaSlip_edit(num):
            return f'CLambdaSlip             {num}   {num}\n'      

        def Catomicvolume_edit(num):
            return f'Catomicvolume                  {num}\n'
        
        def Cedgedipmindistance_edit(num):
            return f'Cedgedipmindistance            {num}\n'
        
        def interaction_slipslip_edit(num1, num2, num3, num4, num5, num6):
            return f'interaction_slipslip             {num1}  {num2} {num3} {num4} {num5} {num6}\n'
        
        path = 'material.config'
        with open(path) as f:
            lines = f.readlines()
            
        # Update material parameters
        lines[61] = SolidSolutionStrength_edit(params[i][0])
        lines[68] = n_slip_edit(params[i][1])
        lines[66] = rhoedge0_edit(params[i][2])
        lines[75] = CLambdaSlip_edit(params[i][3])
        lines[78] = Catomicvolume_edit(params[i][4])
        lines[79] = Cedgedipmindistance_edit(params[i][5])
        lines[82] = interaction_slipslip_edit(params[i][6], params[i][7], params[i][8], 
                                            params[i][9], params[i][10], params[i][11])
        
        # Write back to file
        with open('material.config', 'w') as f:
            f.writelines(lines)
    
    def run_single_simulation(self, i, params):
        """
        Run a single simulation and return results
        
        Parameters:
            i: Simulation index
            params: Array of parameter values
            
        Returns:
            values: Simulation results (strain and stress)
        """
        self.edit_material_parameters(i, params)
        
        # Create unique filename
        filename = '_'.join(str(float(p)) for p in params[i])
        j = i
        
        # Run simulation
        error_code = self.run_simulation(filename, j, wait=True)
        print(f"模拟错误代码: {error_code}")
        
        # Save result files
        os.makedirs(f'workbench/{filename}_{j}', exist_ok=True)
        shutil.copy2('postProc/Myself_tensionX.txt', f'workbench/{filename}_{j}/{filename}.txt')
        shutil.copy2('material.config', f'workbench/{filename}_{j}/material.config')
        
        # Process results
        values = self.preprocess_results(f'workbench/{filename}_{j}/{filename}.txt', to_csv=False)
        print(f'完成模拟 #{i}')
        
        return values
    
    def preprocess_results(self, path, to_csv=False):
        """"
        Preprocess simulation result file
        
        Parameters:
            path: File path
            to_csv: Whether to save as CSV
            
        Returns:
            [strain array, stress array]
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
        
        return [np.array(strain), np.array(stress)]
    
    def get_hardening_rate(self, strain, stress, i):
        """Calculate hardening rate (slope of stress-strain curve)"""
        return (stress[i+1] - stress[i]) / (strain[i+1] - strain[i])
    
    def calculate_hardening_rates(self, strain, stress):
        """Calculate hardening rates for entire curve"""
        hr = []
        for i in range(len(strain)-1):
            hr.append(self.get_hardening_rate(strain, stress, i))
        return np.array(hr)
    
    def load_experimental_data(self, path):
        """Load experimental data"""
        df = pd.read_csv(path)
        exp_stress = np.array(df['2'].fillna(0)) * 1e6  # 转换为MPa
        exp_strain = np.array(df['1'].fillna(0))
        
        # Get simulation strain range
        sim_strain = np.array(df['6'].fillna(0))
        x_min, x_max = 0, exp_strain.max()
        prune = np.logical_and(sim_strain >= x_min, sim_strain < x_max)
        sim_strain = sim_strain[prune]
        
        # Interpolate to simulation strain points
        f = interp1d(exp_strain, exp_stress, bounds_error=False, fill_value="extrapolate")
        exp_stress_interp = f(sim_strain)
        
        return exp_stress_interp, sim_strain
    
    def D1_loss(self, exp_stress, sim_stress):
        """Calculate D1 loss (normalized root mean square error)"""
        
        return np.sqrt(np.sum(np.square(sim_stress - exp_stress)) / np.sqrt(np.sum(np.square(exp_stress))))
    
    def hardening_rate_loss(self, exp_stress, sim_strain, sim_stress):
        """Calculate hardening rate loss"""
        hr_sim = self.calculate_hardening_rates(sim_strain, sim_stress)
        hr_exp = self.calculate_hardening_rates(sim_strain, exp_stress)
        return np.sqrt(np.sum(np.square(hr_sim - hr_exp)) / np.sqrt(np.sum(np.square(hr_exp))))
    
    def combined_loss(self, exp_stress, sim_strain, sim_stress, w1=0.5, w2=0.5):
        """Calculate combined loss (weighted sum of D1 loss and hardening rate loss)"""
        d1 = self.D1_loss(exp_stress, sim_stress)
        d_hr = self.hardening_rate_loss(exp_stress, sim_strain, sim_stress)
        return w1 * d1 + w2 * d_hr


def run_sobol_analysis():
    """
    Main function to execute Sobol sensitivity analysis
    """
    # Define parameter space
    problem = {
    'num_vars': 12,
    'names': [
    'SolidSolutionStrength', 'n_slip', 'rhoedge0', 'CLambdaSlip',
    'Catomicvolume', 'Cedgedipmindistance', 'interaction_slipslip1',
    'interaction_slipslip2', 'interaction_slipslip3', 'interaction_slipslip4',
    'interaction_slipslip5', 'interaction_slipslip6'
    ],
    'bounds': [
    [200, 600], # SolidSolutionStrength
    [1, 10], # n_slip
    [1, 1000], # rhoedge0
    [10, 100], # CLambdaSlip
    [1, 10], # Catomicvolume
    [1, 30], # Cedgedipmindistance
    [0.01, 1], # interaction_slipslip1
    [0.01, 1], # interaction_slipslip2
    [0.01, 1], # interaction_slipslip3
    [0.01, 1], # interaction_slipslip4
    [0.01, 1], # interaction_slipslip5
    [0.01, 1] # interaction_slipslip6
    ]
    }
    
    # Generate Saltelli samples
    print("Generating Saltelli samples...")
    param_values = saltelli.sample(problem, 20)
    print(f"Generated {len(param_values)} parameter combinations")
    
    # Initialize DAMASK simulator
    simulator = DamaskSimulator()
    
    # Load experimental data
    print("Loading experimental data...")
    exp_stress, exp_strain = simulator.load_experimental_data('exp.csv')
    print(f"Number of experimental data points: {len(exp_stress)}")
    
    # Run all simulations and calculate losses
    print("Starting simulations...")
    Y = []
    
    for i, params in enumerate(param_values):
        print(f"Running simulation {i+1}/{len(param_values)}")
        try:
            # Run simulation
            sim_strain, sim_stress = simulator.run_single_simulation(i, [params])
            
            # Ensure consistent data length
            min_len = min(len(exp_stress), len(sim_stress))
            exp_stress_trimmed = exp_stress[:min_len]
            sim_stress_trimmed = sim_stress[:min_len]
            sim_strain_trimmed = exp_strain[:min_len]  # Use experimental strain data
            
            # Calculate loss
            loss = simulator.combined_loss(
                exp_stress_trimmed, 
                sim_strain_trimmed, 
                sim_stress_trimmed,
                0.5, 0.5
            )
            Y.append(loss)
            
            print(f"Simulation {i+1} completed, loss value: {loss:.4f}")
            
        except Exception as e:
            print(f"Simulation {i+1} failed: {str(e)}")
            Y.append(np.nan)  # Use NaN for failed simulations
    
    # Save results
    Y = np.array(Y)
    pd.DataFrame(Y).to_csv('iteration_results.csv', index=False)
    print("Simulation results saved to iteration_results.csv")
    
    # Perform Sobol analysis (skip NaN values)
    valid_indices = ~np.isnan(Y)
    Y_valid = Y[valid_indices]
    param_values_valid = param_values[valid_indices]
    
    if len(Y_valid) > 0:
        print("Performing Sobol analysis...")
        Si = sobol.analyze(
            problem, Y_valid, 
            calc_second_order=True, 
            conf_level=0.95, 
            print_to_console=True
        )
        
        # Save sensitivity analysis results
        T_Si, first_Si, (idx, second_Si) = sobol.Si_to_pandas_dict(Si)
        
        pd.DataFrame(T_Si['ST'], index=problem['names']).to_csv('T_Si.csv')
        pd.DataFrame(first_Si['S1'], index=problem['names']).to_csv('first_Si.csv')
        pd.DataFrame(second_Si['S2'], index=idx).to_csv('second_Si.csv')
        
        print("Sensitivity analysis results saved")
    else:
        print("No valid simulation results available for sensitivity analysis")


if __name__ == '__main__':
    # 执行Sobol敏感性分析
    run_sobol_analysis()