"""Python file for establishing global variables that change from experiment to experiment. Each global variable should be notated with 
all caps."""
### Global Variables for demo data set
# Variable for reading files
PATH_SEPARATOR = '\\' # input how folders are separator in the file path
SEPARATORS = '_' # underscore or dash usually, based on how the files are named

# Variables for Center Finding Algorithm
CENTER_GUESS = (465, 475)
RADIUS_GUESS = 35
DISK_RADIUS = 3 
THRESHOLD = 3000

# Variable for Generating Background
CORNER_RADIUS = 20
CHECK_NUMBER = 50

# Variables for Masking
MASK_CENTER = [525, 515] # x, y position for mask
MASK_RADIUS = 50 # radius for mask
ADDED_MASK = [[578, 505, 50], [472, 554, 50]]
#ADDED_MASK = []

# Used throughout code as the threshold for cutting out date. This is the default value but other values can be set for the functions using this variable
STD_FACTOR = 3

# Specifies the maximum number of workers to be used when running concurrent.futures
MAX_PROCESSORS = 8

# Adjust figure size 
FIGSIZE = (12,4)

# Electron beam kinetic energy in keV (3700 = 3.7 MeV at SLAC MeV-UED, 90 for a 90 keV source). gued_theory checks
# that the ELSEPA files in PATH_DCS were made for this energy. gued_theory.set_beam_energy() switches it at run time.
BEAM_ENERGY = 3700

# Path for Theory Package. Defaults to the ELSEPA files shipped in this repository for BEAM_ENERGY, found relative to
# this file so imports work from any working directory. Set to your own folder of .dat files to use other form factors.
import os as _os
PATH_DCS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'packages', 'dcs_repositiory',
                         f"{BEAM_ENERGY / 1000:g}MeV" if BEAM_ENERGY >= 1000 else f"{BEAM_ENERGY:g}keV", '')
