# Processes per GPU, one seed each, by critic size (owner). Used by run.sh and tested by bench.sh.
CRITIC_WORKERS="${CRITIC_WORKERS:-D2W512=7 D4W1024=5 D4W1536=3}"
