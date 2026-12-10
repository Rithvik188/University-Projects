import os
import shutil
import zipfile

def main():
    # Define paths
    source_dir = os.path.abspath(os.path.dirname(__file__)) # Assumes script is in project root
    desktop_dir = os.path.expanduser("~/Desktop")
    
    # Handle OneDrive Desktop case for Windows if it exists
    onedrive_desktop = os.path.expanduser("~/OneDrive/Desktop")
    if os.path.exists(onedrive_desktop):
        desktop_dir = onedrive_desktop
        
    codebase_dir = os.path.join(desktop_dir, "codebase")
    zip_path = os.path.join(desktop_dir, "codebase.zip")

    # Filter definitions
    include_exts = {".py", ".in", ".md", ".txt", ".sh", ".json"}
    exclude_exts = {".dump", ".mp4", ".gif", ".png", ".jpg", ".jpeg", ".pdf", ".csv", ".npy", ".pt", ".pth"}
    exclude_dirs = {"__pycache__", ".git", "venv"}

    # Clean up previous runs if they exist
    if os.path.exists(codebase_dir):
        print(f"Removing existing directory: {codebase_dir}")
        shutil.rmtree(codebase_dir)
    if os.path.exists(zip_path):
        print(f"Removing existing zip file: {zip_path}")
        os.remove(zip_path)

    # Create new codebase directory
    os.makedirs(codebase_dir)
    print(f"Created codebase directory at: {codebase_dir}")

    copied_files_count = 0

    # Walk through the project directory
    for root, dirs, files in os.walk(source_dir):
        # Modify dirs in-place to skip excluded directories
        dirs[:] = [d for d in dirs if d not in exclude_dirs]

        for file in files:
            ext = os.path.splitext(file)[1].lower()
            
            # Check inclusion criteria
            # Note: files like "in.lammps" might be detected differently. 
            # In "in.production_80k", the extension is ".production_80k". 
            # Wait, the prompt said ".in (LAMMPS configs)".
            # Usually LAMMPS files are named "in.something" or "something.in".
            # Let's handle both.
            
            is_included = ext in include_exts or file.startswith("in.")
            
            # Check exclusion criteria
            is_excluded = ext in exclude_exts
            
            if is_included and not is_excluded:
                # Calculate relative path to preserve directory structure
                rel_path = os.path.relpath(root, source_dir)
                
                if rel_path == ".":
                    dest_dir = codebase_dir
                else:
                    dest_dir = os.path.join(codebase_dir, rel_path)
                
                if not os.path.exists(dest_dir):
                    os.makedirs(dest_dir)
                    
                src_file = os.path.join(root, file)
                dest_file = os.path.join(dest_dir, file)
                
                shutil.copy2(src_file, dest_file)
                copied_files_count += 1

    print(f"Copied {copied_files_count} files.")

    # Compress the directory into a zip file
    print(f"Compressing to {zip_path}...")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(codebase_dir):
            for file in files:
                file_path = os.path.join(root, file)
                # Maintain the 'codebase/' folder inside the zip
                rel_path = os.path.relpath(file_path, desktop_dir)
                zipf.write(file_path, rel_path)

    print("Packaging complete!")

if __name__ == "__main__":
    main()
