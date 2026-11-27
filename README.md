# R2Fconverter



## Notes on how to install the python environment.

*install miniconda,
[link](https://hpc.nist.gov/quick-reference/miniforge-windows-install.shtml#automatic-installation)


* Install python environment

* `conda env create -f environment.yml`

This will install python 3.10 and make an environmet sci_env_310

It will fail, becaause it cannot find the keyshight driver. Download the 64 bit driver for python 3.10 form here
[LINK](https://www.keysight.com/us/en/lib/software-detail/driver/daq970-data-acquisition-system-python-instrument-drivers.html)

* Unzip the file, navigate to the whl file and Download

`pip install keysight_ktdaq970-1.2.1-cp310-cp310-win_amd64.whl`


check install



## Requirments

  pip install pyvisa
  pip install pyvisa-py

## download
https://www.ni.com/en/support/downloads/drivers/download/packaged.ni-visa.548367.html
  
  
