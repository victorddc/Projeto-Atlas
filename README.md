# Projeto Atlas — reconstrução de fontes

Aplicação para visualização de eventos TrackML e reconstrução de trajetórias com uma EdgeGNN. Esta cópia reúne os fontes recuperados dos backups do OneDrive e os módulos ausentes reimplementados a partir dos bytecodes disponíveis e das interfaces usadas pelo restante do projeto.

## Estado desta branch

Os módulos recuperados do backup são de 12–13/09/2026. Os seis módulos que não tinham fonte foram reimplementados: `ml/continual_training.py`, `ml/reconstruction_metrics.py`, `ml/training_protocol.py`, `ml/reconstruction_diagnostics.py`, `services/training_library.py` e `utils/training_lock.py`. As versões reimplementadas preservam as interfaces e regras observadas, mas não são uma restauração literal dos arquivos originais.

Esta branch é uma recuperação de trabalho, não uma versão validada para apresentação. A fonte das dependências, testes e scripts que não foram localizados continua ausente. A aplicação e os treinos precisam de validação funcional antes de serem considerados reproduzíveis. Não foram incluídos dados CSV, ambientes virtuais nem checkpoints de treinamento.

A branch `main` permanece preservada. Esta branch contém os arquivos recuperados e reimplementados para revisão isolada.
