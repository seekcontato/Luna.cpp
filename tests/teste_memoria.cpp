#include "luna/memory.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace {

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct TempDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("luna-memory-test-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));

    TempDirectory() { std::filesystem::create_directories(path); }
    ~TempDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

} // namespace

int main() {
    try {
        TempDirectory temp;
        const auto file = temp.path / "memories.jsonl";
        std::string error;
        uint64_t first_id = 0;
        uint64_t second_id = 0;
        const std::string note =
            "Café com canela; moagem média e água a 92 graus.\nPreferência: \"sem açúcar\".";

        {
            luna::MemoryStore store(file.string());
            expect(store.load(&error), "arquivo ausente deve carregar como memória vazia");
            expect(store.entries().empty(), "a loja inicial deve estar vazia");
            expect(!store.add("  \t\n", nullptr, &error), "nota vazia deve ser recusada");
            expect(!store.add(std::string(2049, 'x'), nullptr, &error),
                   "nota acima de 2.048 bytes deve ser recusada");
            expect(store.add(note, &first_id, &error), "nota UTF-8 deve ser gravada");
            expect(first_id == 1, "primeiro id deve começar em 1");
            expect(store.add("O chá verde fica na prateleira superior.", &second_id, &error),
                   "segunda nota deve ser gravada");
            expect(second_id == 2, "ids devem avançar entre notas");
        }

        {
            luna::MemoryStore reloaded(file.string());
            expect(reloaded.load(&error), "notas devem sobreviver a nova sessão");
            expect(reloaded.entries().size() == 2, "as duas notas devem ser recuperadas");
            expect(reloaded.entries()[0].text == note, "UTF-8, aspas e quebra de linha devem fazer round-trip");

            const auto hits = reloaded.recall("café canela moagem", 3);
            expect(hits.size() == 1 && hits[0].id == first_id,
                   "recall lexical deve encontrar a nota relevante");
            expect(reloaded.recall("astronomia telescópio", 3).empty(),
                   "recall sem sobreposição deve ficar vazio");

#if !defined(_WIN32)
            struct stat st{};
            expect(::stat(file.c_str(), &st) == 0, "arquivo persistido deve existir");
            expect((st.st_mode & 0777) == 0600, "arquivo deve ficar privado ao proprietário");
#endif

            expect(reloaded.erase(first_id, &error), "remoção por id deve funcionar");
            expect(reloaded.load(&error), "loja deve recarregar após remoção");
            expect(reloaded.entries().size() == 1 && reloaded.entries()[0].id == second_id,
                   "remoção deve preservar as outras notas");
            expect(!reloaded.erase(first_id, &error), "id removido não deve ser removido novamente");
            expect(reloaded.clear(&error), "limpeza total deve funcionar");
            expect(reloaded.load(&error) && reloaded.entries().empty(),
                   "limpeza deve persistir entre sessões");
        }

        std::cout << "todos os testes de memória passaram\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "falha nos testes de memória: " << e.what() << '\n';
        return 1;
    }
}
