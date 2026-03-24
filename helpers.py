import yaml
import matplotlib.pyplot as plt

def load_config(filepath='config.yaml'):
    """
    Loads visualization configuration parameters from a YAML file.
    
    Args:
        filepath (str, optional): The path to the configuration file. Defaults to 'config.yaml'.
        
    Returns:
        dict: The loaded configuration dictionary, or an empty dictionary if missing.
    """
    try:
        with open(filepath, 'r') as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}

def apply_global_plot_settings(plot_settings):
    """
    Applies global matplotlib rc settings from a configuration dictionary.
    
    Args:
        plot_settings (dict): Dictionary mapping configuration keys for plot sizing.
    """
    MEDIUM_SIZE = plot_settings.get('medium_size', 14)
    BIGGER_SIZE = plot_settings.get('bigger_size', 18)

    plt.rcdefaults()
    try:
        plt.rc('text', usetex=True)
        plt.rc('text.latex', preamble=r'\usepackage{mathrsfs} \usepackage{amsmath} \usepackage{amssymb}')
    except RuntimeError:
        print("Warning: LaTeX not found. Plots will be generated without it.")
        plt.rc('text', usetex=False)

    plt.rc('font', size=BIGGER_SIZE)
    plt.rc('font', family='serif')
    plt.rc('axes', titlesize=BIGGER_SIZE)
    plt.rc('axes', labelsize=BIGGER_SIZE)
    plt.rc('xtick', labelsize=BIGGER_SIZE)
    plt.rc('ytick', labelsize=BIGGER_SIZE)
    plt.rc('legend', fontsize=MEDIUM_SIZE)
    plt.rc('figure', titlesize=BIGGER_SIZE)