#!/usr/bin/env bash
# Run from models/highlighting/compact with an activated Python environment.
set -euo pipefail
umask 077
: "${MAIL_JAR:?Set MAIL_JAR to the Mail shared Android runtime classes.jar}"
quality=$(realpath "${1:?Expected generated quality directory}")
work=$(realpath -m "${2:?Expected new output directory}")
mkdir "$work"
(cd "$quality" && sha256sum -c "$OLDPWD/../../../datasets/highlighting/splits.sha256")
cache="${GRADLE_USER_HOME:-$HOME/.gradle}/caches/modules-2/files-2.1"
stdlib=("$cache"/org.jetbrains.kotlin/kotlin-stdlib/2.4.21/*/kotlin-stdlib-2.4.21.jar)
coroutines=("$cache"/org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm/1.11.0/*/kotlinx-coroutines-core-jvm-1.11.0.jar)
compiler=("$cache"/org.jetbrains.kotlin/{kotlin-stdlib,kotlin-reflect,kotlin-compiler-embeddable,kotlin-script-runtime}/2.4.21/*/*.jar
          "${coroutines[0]}" "$cache"/org.jetbrains/annotations/23.0.0/*/annotations-23.0.0.jar)
cp="$MAIL_JAR:${coroutines[0]}:${stdlib[0]}"
java -cp "$(IFS=:; echo "${compiler[*]}")" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
    -no-stdlib -no-reflect -jvm-target 17 -Xfriend-paths="$MAIL_JAR" -classpath "$cp" -d "$work/classes" *.kt
reader=(java -XX:ActiveProcessorCount=4 -Xmx1g -cp "$work/classes:$cp" com.otusfoss.mail.feature.read.domain.DriverKt)
python -m unittest test_compact
python ../../../datasets/highlighting/compact_threads.py > "$work/threads.jsonl"
for split in fit cal threads; do
    source_dir="$quality"
    if [[ $split == threads ]]; then source_dir="$work"; fi
    python encode.py < "$source_dir/$split.jsonl" | "${reader[@]}" > "$work/$split.tsv"
done
OPENBLAS_NUM_THREADS=1 python train.py "$quality" "$work"
python encode.py < "$quality/dev.jsonl" | "${reader[@]}" "$work/compact.bin" |
    python evaluate.py "$quality/dev.jsonl" | tee "$work/dev.json"
