# Дообучение квантованной модели unsloth/Qwen2.5-7B задаче генерирования ответов на вопросы по документации ADCM

Репозиторий содержит код для дообучения, оценки и инференса генеративной языковой модели.  
Модель дообучена с помощью LoRA на собственном датасете и решает задачу генерирования ответов на вопросы по документации ADCM.

---

## Стек

- Python 3.10+
- PyTorch, Hugging Face Transformers
- PEFT (LoRA)
- Datasets, Evaluate

---

## Требования

### Для инференса
- GPU с 8+ ГБ VRAM (опционально — работает и на CPU)
- Или Google Colab (бесплатный T4 — 16 ГБ VRAM)

### Для дообучения
Обучение проводилось в **Google Colab** (GPU T4, 16 ГБ VRAM).

---

## Данные

Датасет собран вручную на основе документации системы и хранится в формате JSON:

```json
{
    "id": "16",
    "input": "Before installing a new cluster it is recommended to run the Precheck action. By doing this, you make sure that all necessary YUM repositories are available, the cluster does not contain hosts with the same IP addresses, and all other prerequisites are met. Do the following: Apply the Precheck action to the cluster selected on the Clusters page by clicking the clicking icon in the Actions column. Verify the requested action in the opened window. Open the Jobs page and wait until the running job is completed. After this, click the first item in the job list. View logs in the window that opens. To download logs, click Download. There are two ways to install cluster services: Whole cluster. In this method all services are installed automatically one by one after applying the Install action to a cluster. Single services. In this method each service is installed manually after applying one or more actions to it. This way is also suitable for installing new services in the already deployed cluster. In both cases each service starts automatically after installation.  NOTE In case of errors, you can find logs on the Jobs page.  To install all cluster services within a single action, follow the steps: Apply the Install action to the cluster selected on the Clusters page by clicking the clicking icon in the Actions column. Verify the requested action in the opened window. Notice that setting the Reboot cluster servers after installation flag leads to the hosts being reboot after the installation is completed. Otherwise, the reboot should be done manually. Wait until the job is completed. If some service fails during installation, but the preceding services are installed successfully, you can try to fix errors and restart installation of all failed services. To do this, select the Reinstall action in the Actions column on the Clusters page. To install one or several cluster services manually, add these services to the cluster and then perform the actions described  in the following subsections. The process of installing the ADB service differs from all other services.  CAUTION Notice that services are installed one by one. Do not install another service until the installation of the previous one is completed.  Open the Services tab on the cluster page. Find the row corresponding to the ADB service, click the clicking icon in the Actions column, and select the Install ADB action. Verify the action in the opened window. Wait until the job is completed. Then check that the ADB service state is changed from created to installed. Click the clicking icon in the Actions column again and select the Init cluster action. Verify the action in the opened window. Wait until the job is completed. Then check that the ADB service state is changed from installed to initialized. Open the Services tab on the cluster page. For each service that should be installed, click the clicking icon in the Actions column and select the Install action. Verify the action in the opened window. Wait until the job is completed. Then check that the service state has changed from created to a new value that is shown in the New states of ADB services after installation table. Repeat the previous actions for other services that should be installed.  IMPORTANT  When you install services manually, one by one, use the following order: ADB, Chrony, ADB to ADB, PXF, ADB ClickHouse Connector, ADB to Kafka, Kafka to ADB. As a result of successful installation, the cluster and its services change their state according to the following rules: The cluster state, displayed in the State field on the Clusters page, is being changed from created to running. The state of cluster services, displayed on the Services tab of the cluster page, is being changed from created to a new value that is shown in the table below. ADB initialized Chrony synced PXF installed ADB ClickHouse Connector installed ADB to ADB installed ADB to Kafka installed Kafka to ADB installed In order to create a default database for the new ADB cluster, perform the following actions: Open the Services tab on the cluster page and select the Create database action in the drop-down list of actions, available for the ADB service. Verify the requested action in the opened window. Wait until the creation process is completed.  NOTE In case of errors, you can find logs on the Jobs page.  Make sure that the new database is successfully created. To do this: Connect to the ADB master host (via SSH, etc.) and log in under the default user gpadmin. $ sudo su - gpadmin List all ADB databases. psql -l. Каков правильный порядок установки сервисов при ручной установке?",
    "output": "Правильный порядок установки сервисов при ручной установке: ADB, Chrony, ADB to ADB, PXF, ADB ClickHouse Connector, ADB to Kafka, Kafka to ADB."
},
```