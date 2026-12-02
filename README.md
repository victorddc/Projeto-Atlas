# Projeto Atlas — fontes recuperados

Esta branch reúne os arquivos de código mais recentes que localizei nos backups do OneDrive: interface e serviços de 12/09/2026 e reconstrução/ML de 13/09/2026.

**Esta cópia é parcial e não executa sozinha.** Faltam módulos importados pelo código que não foram encontrados como fonte: `services/training_library.py`, `ml/continual_training.py`, `ml/reconstruction_metrics.py`, `ml/training_protocol.py`, `ml/reconstruction_diagnostics.py` e `utils/training_lock.py`. O OneDrive contém apenas arquivos compilados para alguns deles; eles não foram tratados como substitutos do código-fonte. Também não foram encontrados todos os requisitos, testes e scripts mencionados nos relatórios.

A branch principal `main` foi preservada sem alterações. Esta branch não inclui ambientes virtuais, dados CSV do TrackML, checkpoints de treinamento nem arquivos temporários.
