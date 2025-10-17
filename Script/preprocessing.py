import subprocess

subprocess.run(['pip', 'uninstall', '-y', 'mistralai'], check=True)
subprocess.run(['pip', 'install', 'mistralai==1.8.2'], check=True)