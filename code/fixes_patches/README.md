# Our changes to the authors' code, one patch per git commit

`code/GARLIC` already contains the fixed code. These patches show each fix on its own, with the reason in the
commit message. To rebuild the fixed code from the authors' repository:

    git clone https://github.com/Applied-Machine-Learning-Lab/GARLIC
    cd GARLIC && git checkout 4fe6c03 && git checkout -b fixes
    git am /path/to/code/fixes_patches/*.patch
