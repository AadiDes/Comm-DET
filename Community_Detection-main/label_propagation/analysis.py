import subprocess

def run_analysis():
    for x in range(10, 202, 2):
        subprocess.run(["python", "prop.py", "--erdos_renyi_vertices", f"{x}"])

def main():
    run_analysis()

if __name__ == '__main__':
    main()
