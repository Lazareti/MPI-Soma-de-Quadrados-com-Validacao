#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    int rank, tamanho;
    const int N = 40;

    int *vetor_global = NULL;
    int *vetor_local = NULL;
    int quantidade_local;

    int soma_local = 0;
    int soma_global = 0;
    int soma_sequencial = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &tamanho);

    if (N % tamanho != 0) {
        if (rank == 0) {
            printf("Erro: N = %d deve ser divisivel pela quantidade de processos = %d\n", N, tamanho);
        }
        MPI_Finalize();
        return 1;
    }

    quantidade_local = N / tamanho;

    vetor_local = (int *) malloc(quantidade_local * sizeof(int));
    if (vetor_local == NULL) {
        printf("Erro de alocacao de memoria no processo %d\n", rank);
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        vetor_global = (int *) malloc(N * sizeof(int));
        if (vetor_global == NULL) {
            printf("Erro de alocacao de memoria no processo root\n");
            free(vetor_local);
            MPI_Finalize();
            return 1;
        }

        for (int i = 0; i < N; i++) {
            vetor_global[i] = i + 1;
        }

        printf("Iniciando execucao paralela com %d processos...\n\n", tamanho);
    }

    MPI_Scatter(vetor_global, quantidade_local, MPI_INT,
                vetor_local, quantidade_local, MPI_INT,
                0, MPI_COMM_WORLD);

    // Calculo local
    for (int i = 0; i < quantidade_local; i++) {
        soma_local += vetor_local[i] * vetor_local[i];
    }

    // Impressao dos processos
    for (int processo = 0; processo < tamanho; processo++) {
        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == processo) {
            printf("[DEBUG] Processo %d - Quadrados locais: %d^2 + ... + %d^2 = %d\n",
                   rank,
                   vetor_local[0],
                   vetor_local[quantidade_local - 1],
                   soma_local);
            fflush(stdout);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    MPI_Reduce(&soma_local, &soma_global, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Calculo sequencial
        for (int i = 1; i <= N; i++) {
            soma_sequencial += i * i;
        }

        printf("\n[RESULTADO] Processo root (0):\n");
        printf("  Soma global (via MPI_Reduce) = %d\n", soma_global);
        printf("  Soma esperada (via formula)  = %d\n", soma_sequencial);

        if (soma_global == soma_sequencial) {
            printf("  Resultado validado com sucesso.\n");
        } else {
            printf("  Os valores nao conferem.\n");
        }
    }

    free(vetor_local);

    if (rank == 0) {
        free(vetor_global);
    }

    MPI_Finalize();
    return 0;
}