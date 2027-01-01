class Solution:
    def isValid(self, s: str) -> bool:
        stack = []
        parensStore = {")": "(", "]": "[", "}": "{"}

        for char in s:
            if char in parensStore:
                if stack and (stack[-1] == parensStore[char]):
                    stack.pop()
                else:
                    return False
            else:
                stack.append(char)

        if not stack:
            return True

        return False
