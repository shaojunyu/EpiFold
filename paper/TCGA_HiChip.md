## CNV-related data

ref: Three-dimensional genome landscape of primary human cancers <https://www.nature.com/articles/s41588-025-02188-0>

- data: <https://gdc.cancer.gov/about-data/publications/TCGA-HiChIP-2024>

```bash
mkdir -p data/TCGA_HiChIP
cd data/TCGA_HiChIP

# download the CNV calls
wget "https://api.gdc.cancer.gov/data/aad08a42-b9c6-4c94-a24d-a1271b096e31" -O "WGS_ASCAT_CNV_calls.tar.gz"
# download the metadata
wget "https://api.gdc.cancer.gov/data/2188fa64-dc1f-4609-9ec8-c249b1121861" -O "TCGA_HiChIP_metadata.tsv"
# download the HiChIP data
wget -O "TCGA_HiChIP_hic.tar.gz" https://api.gdc.cancer.gov/data/c50c94a0-5d41-4181-a097-6ffc7a6ce48b
tar -xzf TCGA_HiChIP_hic.tar.gz

# convert .hic to .cool
mkdir -p cool
for file in TCGA_HiChIP_hic/*.hic; do
    base=$(basename "$file" .hic)
    echo "Converting $file to cool/${base}_5kb.cool"
    srun -p genomicsguest -A b1042 -t 2-00:00:00 -c 2 --mem 10G \
        hic2cool convert -r 5000 -p 1 "$file" "cool/${base}_5kb.cool" &
    # get return code of the last command, if it's not 0, print an error message and exit
    # if [ $? -ne 0 ]; then
    #     echo "Error converting $file to cool format. Exiting."
    #     exit 1
    # fi
done

```
