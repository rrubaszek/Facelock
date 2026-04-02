pip-compile requirements.in        # generates requirements.txt with all transitive deps pinned
pip-sync requirements.txt          # installs exactly what's in the lockfile, nothing more

pip-compile requirements.in -o requirements.txt